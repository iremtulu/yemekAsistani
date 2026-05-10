"""
Türk Mutfağı Sağlıklı Beslenme Chatbot

Mimari:
  1. DishDatabase  – turk_yemekleri.json'dan fuzzy arama + filtre
  2. IntentRouter   – soru niyetini + yemek adlarını çıkarır
  3. MT5Generator   – fine-tuned mT5 ile doğal dil cevabı üretir
  4. RAGEngine      – ChromaDB + Sentence-Transformers ile semantik arama
  5. ChatBot        – hepsini birleştiren ana sınıf

Akış: Belirli yemek adı → şablon cevap (halüsinasyon sıfır).
      Yemek bulunamadı → RAG semantik arama → bağlam + mT5 üretim.
"""

import difflib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from rag_engine import RAGEngine
from recipe_scraper import get_recipe, get_recipe_as_text, Recipe

ROOT = Path(__file__).parent.parent
DISHES_PATH = ROOT / "turk_yemekleri.json"
MODEL_PATH = Path(__file__).parent / "mt5_model"

_TR_LOWER = str.maketrans("ÇĞIİÖŞÜ", "çğıiöşü")
_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER).lower()


def _ascii_fold(text: str) -> str:
    """Türkçe karakterleri ASCII karşılıklarına çevirir (fuzzy match için)."""
    return text.translate(_TR_ASCII).translate(_TR_LOWER).lower()


# ──────────────────────────────────────────────────────────────────────────────
# Yemek Veritabanı
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Dish:
    id: str
    display_name: str
    category: str
    calories_per_100g: int
    portion_size: str
    portion_calories: int
    protein_g: float
    fat_g: float
    carb_g: float
    fiber_g: float
    diet_suitability: str
    health_tips: str
    allergens: str
    region: str


class DishDatabase:
    def __init__(self, path: Path = DISHES_PATH):
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.dishes: Dict[str, Dish] = {}
        self._name_index: Dict[str, str] = {}     # lowercase name -> dish id
        self._ascii_index: Dict[str, str] = {}     # ascii-folded name -> dish id
        self._word_to_dishes: Dict[str, List[Tuple[str, int]]] = {}  # ascii word -> [(dish_id, word_count)]

        for item in raw:
            d = Dish(**{k: item.get(k, "") for k in Dish.__dataclass_fields__})
            self.dishes[d.id] = d
            self._name_index[_tr_lower(d.display_name)] = d.id
            ascii_name = _ascii_fold(d.display_name)
            self._ascii_index[ascii_name] = d.id
            words = ascii_name.split()
            for w in words:
                if len(w) >= 3:
                    self._word_to_dishes.setdefault(w, []).append((d.id, len(words)))

        self._all_names = list(self._name_index.keys())
        self._all_ascii = list(self._ascii_index.keys())

    def get(self, dish_id: str) -> Optional[Dish]:
        return self.dishes.get(dish_id)

    def _word_match(self, query_ascii: str) -> Optional[Dish]:
        """Sorgudan anlamlı kelimeleri çıkarıp yemek adı kelimelerine eşleştir."""
        q_words = set(query_ascii.split())
        scores: Dict[str, float] = {}
        for w in q_words:
            if w in self._word_to_dishes:
                for dish_id, name_len in self._word_to_dishes[w]:
                    scores[dish_id] = scores.get(dish_id, 0) + (1.0 / name_len)
        if not scores:
            return None
        best = max(scores, key=scores.get)
        if scores[best] >= 0.3:
            return self.dishes[best]
        return None

    def find_by_name(self, query: str, threshold: float = 0.45) -> Optional[Dish]:
        q = _tr_lower(query.strip())
        q_ascii = _ascii_fold(query.strip())

        if q in self._name_index:
            return self.dishes[self._name_index[q]]
        if q_ascii in self._ascii_index:
            return self.dishes[self._ascii_index[q_ascii]]

        for name, did in self._name_index.items():
            if q in name or name in q:
                return self.dishes[did]
        for name, did in self._ascii_index.items():
            if q_ascii in name or name in q_ascii:
                return self.dishes[did]

        word_hit = self._word_match(q_ascii)
        if word_hit:
            return word_hit

        matches = difflib.get_close_matches(q, self._all_names, n=1, cutoff=threshold)
        if matches:
            return self.dishes[self._name_index[matches[0]]]

        matches = difflib.get_close_matches(q_ascii, self._all_ascii, n=1, cutoff=threshold)
        if matches:
            return self.dishes[self._ascii_index[matches[0]]]
        return None

    def find_multi(self, text: str) -> List[Dish]:
        found = []
        t = _tr_lower(text)
        t_ascii = _ascii_fold(text)

        for name, did in self._name_index.items():
            if name in t:
                found.append(self.dishes[did])
        if not found:
            for name, did in self._ascii_index.items():
                if name in t_ascii:
                    found.append(self.dishes[did])

        if len(found) < 2:
            parts = re.split(
                r"\s+m[ıiuü]\s+|\s+yoksa\s+|\s+ile\s+|\s+ve\s+",
                t_ascii,
            )
            for part in parts:
                part = re.sub(r"\b(daha|az|cok|kalorili|proteinli|hangisi)\b", "", part).strip()
                if len(part) < 3:
                    continue
                d = self._word_match(part)
                if not d:
                    d = self.find_by_name(part, threshold=0.55)
                if d and d not in found:
                    found.append(d)
        return found[:2]

    def by_category(self, category: str) -> List[Dish]:
        c = _tr_lower(category)
        return [d for d in self.dishes.values() if c in _tr_lower(d.category)]

    def lowest_calorie(self, category: Optional[str] = None) -> Optional[Dish]:
        pool = self.by_category(category) if category else list(self.dishes.values())
        return min(pool, key=lambda d: d.calories_per_100g) if pool else None

    def highest_protein(self, category: Optional[str] = None) -> Optional[Dish]:
        pool = self.by_category(category) if category else list(self.dishes.values())
        return max(pool, key=lambda d: d.protein_g) if pool else None


# ──────────────────────────────────────────────────────────────────────────────
# Niyet Sınıflandırıcı
# ──────────────────────────────────────────────────────────────────────────────
INTENT_PATTERNS = {
    "kalori": [
        r"kalori", r"kalorisi", r"kcal", r"ka[cç] kalori", r"kalori de[gğ]eri",
        r"kalori miktar[ıi]", r"enerji de[gğ]eri",
    ],
    "besin": [
        r"protein", r"ya[gğ]\b", r"karbonhidrat", r"lif\b", r"makro",
        r"besin de[gğ]er", r"besin i[cç]eri[gğ]i",
    ],
    "diyet": [
        r"diyet", r"zay[ıi]fla", r"kilo ver", r"rejim", r"diyete uygun",
        r"sa[gğ]l[ıi]kl[ıi] m[ıi]", r"fit",
    ],
    "oneri": [
        r"[oö]ner", r"tavsiye", r"dikkat", r"nas[ıi]l t[uü]ket", r"nas[ıi]l ye",
        r"ne kadar ye", r"porsiyon",
    ],
    "saglik": [
        r"sa[gğ]l[ıi]k", r"fayda", r"yarar", r"vitamin", r"mineral",
        r"hastal[ıi]k", r"tansiyon", r"[sş]eker hast",
    ],
    "kategori": [
        r"ne t[uü]r", r"kategori", r"ne [cç]e[sş]it", r"hangi t[uü]r", r"s[ıi]n[ıi]f",
    ],
    "bolge": [
        r"nere", r"b[oö]lge", r"y[oö]re", r"hangi il", r"nereye [oö]zg[uü]",
        r"nereli", r"nereden",
    ],
    "alerjen": [
        r"alerj", r"gluten", r"laktoz", r"s[uü]t [uü]r[uü]n", r"f[ıi]nd[ıi]k",
        r"allergen", r"uyar[ıi]",
    ],
    "karsilastirma": [
        r"kar[sş][ıi]la[sş]t[ıi]r", r"fark", r"hangisi daha",
        r"(?:^|\s)m[ıiuü](?:\s).*(?:\s)m[ıiuü](?:\s|$)", r"yoksa", r"aras[ıi]",
    ],
    "tarif": [
        r"tarif", r"nas[ıi]l yap[ıi]l[ıi]r", r"malzeme", r"yap[ıi]l[ıi][sş]",
        r"pi[sş]ir", r"haz[ıi]rla", r"yemek yap",
    ],
    "oneri_iste": [
        r"[oö]nerir\s*misin", r"[oö]nerebilir\s*misin", r"ne (ye|i[cç])sem",
        r"ne (ye|i[cç])ebilirim", r"[oö]nerin var m[ıi]",
        r"tavsiye eder\s*misin", r"bana .* [oö]ner",
        r"ne yapmam[ıi] [oö]ner", r"ne pi[sş]irsem",
        r"[oö]neriniz", r"bir [sş]ey [oö]ner",
    ],
    "en_dusuk_kalori": [
        r"en d[uü][sş][uü]k kalori", r"en az kalori", r"en hafif",
        r"en d[uü][sş][uü]k kalorili",
    ],
    "en_yuksek_protein": [
        r"en y[uü]ksek protein", r"en [cç]ok protein", r"en proteinli",
    ],
}


@dataclass
class ParsedQuery:
    intent: str
    dishes: List[Dish] = field(default_factory=list)
    raw_text: str = ""
    category_hint: Optional[str] = None


class IntentRouter:
    def __init__(self, db: DishDatabase):
        self.db = db
        self._compiled = {
            intent: [re.compile(p, re.IGNORECASE) for p in pats]
            for intent, pats in INTENT_PATTERNS.items()
        }
        self._categories = [
            ("tatlı", "Tatlı"), ("tatli", "Tatlı"),
            ("çorba", "Çorba"), ("corba", "Çorba"),
            ("et yemeği", "Et Yemeği"), ("et yemegi", "Et Yemeği"),
            ("tavuk", "Tavuk"),
            ("balık", "Balık"), ("balik", "Balık"),
            ("zeytinyağlı", "Zeytinyağlı"), ("zeytinyagli", "Zeytinyağlı"),
            ("baklagil", "Baklagil"),
            ("pilav", "Pilav"), ("makarna", "Makarna"),
            ("sebze", "Sebze"),
            ("hamur işi", "Hamur İşi"), ("hamur isi", "Hamur İşi"),
            ("kahvaltı", "Kahvaltılık"), ("kahvalti", "Kahvaltılık"),
            ("salata", "Salata"), ("meze", "Meze"),
            ("içecek", "İçecek"), ("icecek", "İçecek"),
        ]

    def parse(self, text: str) -> ParsedQuery:
        t_lower = _tr_lower(text)
        intent = "genel"
        best_score = 0

        for name, patterns in self._compiled.items():
            score = sum(1 for p in patterns if p.search(text))
            if score > best_score:
                best_score = score
                intent = name

        # "en düşük/yüksek" sorguları diğer intent'lere karşı öncelikli
        for priority_intent in ("en_dusuk_kalori", "en_yuksek_protein"):
            if any(p.search(text) for p in self._compiled[priority_intent]):
                intent = priority_intent
                break

        # karşılaştırma kalıpları (mi...mi, yoksa) diğer intent'lere karşı öncelikli
        # AMA malzeme/icerik kelimeleri varsa karsilastirma degil, icerik sorusu
        _ingr_re = re.compile(
            r"(\bya[gğ][ıi]?\b|\bun\b|[sş]eker\b|\btuz\b|\bsu[tü]\b(?!la)|"
            r"\byumurta\b|\btereya[gğ]\w*\b|\bsade\s*ya[gğ]\b|"
            r"\bzeytinya[gğ]\w*\b|\bmalzeme\b|\bkullan[ıi]l\w*\b|\bkonul\w*\b|\beklen\w*\b|"
            r"\bpi[sş]ir\w*\b|\bkoyul\w*\b|\birmik\b|\bpirinc\b|\bpirin[cç]\b|"
            r"\bni[sş]asta\b|\bhamur\b|\bsos\b|\bbaharat\b)",
            re.IGNORECASE,
        )
        if intent != "en_dusuk_kalori" and intent != "en_yuksek_protein":
            has_comparison = any(p.search(text) for p in self._compiled["karsilastirma"])
            has_ingredient = bool(_ingr_re.search(text))
            if has_comparison and has_ingredient:
                intent = "icerik"
            elif has_comparison:
                intent = "karsilastirma"

        # "onerir misin" tarzı sorgular oneri yerine oneri_iste olmalı
        if intent not in ("en_dusuk_kalori", "en_yuksek_protein", "karsilastirma", "icerik"):
            if any(p.search(text) for p in self._compiled["oneri_iste"]):
                intent = "oneri_iste"
            elif any(p.search(text) for p in self._compiled["tarif"]):
                intent = "tarif"

        cat_hint = None
        t_ascii_check = _ascii_fold(text)
        for keyword, cat_name in self._categories:
            if keyword in t_lower or keyword in t_ascii_check:
                cat_hint = cat_name
                break

        if intent == "karsilastirma":
            dishes = self.db.find_multi(text)
        else:
            dishes = []
            d = self.db.find_by_name(text)
            if d:
                dishes = [d]
            else:
                t_ascii = _ascii_fold(text)
                for name, did in self.db._name_index.items():
                    if name in t_lower:
                        dishes.append(self.db.dishes[did])
                if not dishes:
                    for name, did in self.db._ascii_index.items():
                        if name in t_ascii:
                            dishes.append(self.db.dishes[did])
                if not dishes:
                    cleaned = re.sub(
                        r"(kac kalori|kaç kalori|kalori|besin deger|besin değer|"
                        r"diyete uygun|ne tur|ne tür|nereye ozgu|nereye özgü|"
                        r"makro|hakkinda|hakkında|bilgi ver|nedir|nelerdir|"
                        r"nasil yapilir|nasıl yapılır|tarifi|saglik faydalari|"
                        r"sağlık faydaları|tuketirken|tüketirken|nelere dikkat)",
                        "", text, flags=re.IGNORECASE
                    ).strip(" ?.,!")
                    if cleaned:
                        d = self.db.find_by_name(cleaned)
                        if d:
                            dishes = [d]

        return ParsedQuery(intent=intent, dishes=dishes, raw_text=text, category_hint=cat_hint)


# ──────────────────────────────────────────────────────────────────────────────
# mT5 Metin Üretici
# ──────────────────────────────────────────────────────────────────────────────
class MT5Generator:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt: str, max_length: int = 300) -> str:
        inputs = self.tokenizer(
            prompt, return_tensors="pt", max_length=512, truncation=True
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            top_k=50,
            top_p=0.92,
            temperature=0.75,
            no_repeat_ngram_size=3,
            repetition_penalty=1.3,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────────────────────
# Şablon Tabanlı Cevap Üretici (gerçek veriye dayalı, halüsinasyon yok)
# ──────────────────────────────────────────────────────────────────────────────
def _template_kalori(d: Dish) -> str:
    return (
        f"{d.display_name} 100 gramda {d.calories_per_100g} kalori içerir. "
        f"Bir porsiyon ({d.portion_size}) yaklaşık {d.portion_calories} kaloridir."
    )


def _template_besin(d: Dish) -> str:
    return (
        f"{d.display_name} 100 gramda: {d.protein_g}g protein, {d.fat_g}g yağ, "
        f"{d.carb_g}g karbonhidrat ve {d.fiber_g}g lif içerir. "
        f"Toplam kalori: {d.calories_per_100g} kcal/100g."
    )


def _template_diyet(d: Dish) -> str:
    return (
        f"{d.display_name} için diyet uygunluğu: {d.diet_suitability} "
        f"Sağlık notu: {d.health_tips}"
    )


def _template_oneri(d: Dish) -> str:
    return (
        f"{d.display_name} için öneri: {d.health_tips} "
        f"Porsiyon: {d.portion_size}, {d.portion_calories} kcal."
    )


def _template_saglik(d: Dish) -> str:
    parts = [f"{d.display_name}: {d.health_tips}"]
    if d.allergens:
        parts.append(f"Alerjen uyarısı: {d.allergens}.")
    parts.append(f"Diyet uygunluğu: {d.diet_suitability}")
    return " ".join(parts)


def _template_kategori(d: Dish) -> str:
    return f"{d.display_name}, {d.category} kategorisinde bir Türk yemeğidir."


def _template_bolge(d: Dish) -> str:
    if d.region and d.region != "Genel":
        return f"{d.display_name}, {d.region} yöresine özgü bir yemektir. {d.category} kategorisindedir."
    return f"{d.display_name}, Türk mutfağının genelinde yaygın bir yemektir. {d.category} kategorisindedir."


def _template_alerjen(d: Dish) -> str:
    if d.allergens:
        alerjen_text = d.allergens if isinstance(d.allergens, str) else ", ".join(d.allergens)
        return f"{d.display_name} alerjen uyarısı: {alerjen_text}."
    return f"{d.display_name} için bilinen bir alerjen kaydı bulunmamaktadır."


def _template_bilgi(d: Dish) -> str:
    return (
        f"{d.display_name}, {d.category} kategorisinde bir Türk yemeğidir. "
        f"100 gramda {d.calories_per_100g} kcal enerji, {d.protein_g}g protein, "
        f"{d.fat_g}g yağ, {d.carb_g}g karbonhidrat içerir. "
        f"Bölge: {d.region}. Diyet uygunluğu: {d.diet_suitability}"
    )


def _template_karsilastirma(d1: Dish, d2: Dish) -> str:
    lines = [f"{d1.display_name} vs {d2.display_name}:\n"]
    lines.append(f"  Kalori: {d1.display_name} {d1.calories_per_100g} kcal — {d2.display_name} {d2.calories_per_100g} kcal/100g")
    if d1.calories_per_100g != d2.calories_per_100g:
        winner = d1 if d1.calories_per_100g < d2.calories_per_100g else d2
        lines.append(f"  → Daha düşük kalorili: {winner.display_name}")

    lines.append(f"  Protein: {d1.display_name} {d1.protein_g}g — {d2.display_name} {d2.protein_g}g")
    if d1.protein_g != d2.protein_g:
        winner = d1 if d1.protein_g > d2.protein_g else d2
        lines.append(f"  → Daha yüksek proteinli: {winner.display_name}")

    lines.append(f"  Lif: {d1.display_name} {d1.fiber_g}g — {d2.display_name} {d2.fiber_g}g")

    lines.append(f"  Diyet: {d1.display_name}: {d1.diet_suitability.split('.')[0]} — {d2.display_name}: {d2.diet_suitability.split('.')[0]}")
    return "\n".join(lines)


TEMPLATE_MAP = {
    "kalori": _template_kalori,
    "besin": _template_besin,
    "diyet": _template_diyet,
    "oneri": _template_oneri,
    "saglik": _template_saglik,
    "kategori": _template_kategori,
    "bolge": _template_bolge,
    "alerjen": _template_alerjen,
    "genel": _template_bilgi,
}


# ──────────────────────────────────────────────────────────────────────────────
# Günlük Sohbet Yanıtları
# ──────────────────────────────────────────────────────────────────────────────
CASUAL_PATTERNS: List[Tuple[re.Pattern, List[str]]] = [
    # Selamlaşma
    (re.compile(r"^(merhaba|selam|hey|hi|hello|sa|selamun|helo)\b", re.I), [
        "Merhaba! Ben Beslenme Asistaniyim. Turk yemekleri hakkinda kalori, besin degeri, diyet gibi sorular sorabilirsin.",
        "Selam! Sana Turk mutfagi ve saglikli beslenme konusunda yardimci olabilirim. Ne sormak istersin?",
        "Merhaba! Bugün hangi yemek hakkinda bilgi almak istersin?",
    ]),
    # Nasılsın
    (re.compile(r"(nas[ıi]ls[ıi]n|naber|naber(sin)?|ne haber|nas[ıi]l gidiyor|keyifler nas[ıi]l)", re.I), [
        "Iyiyim, tesekkurler! Ben bir beslenme asistaniyim. Sana Turk yemekleri hakkinda bilgi verebilirim. Ne merak ediyorsun?",
        "Gayet iyiyim! Bugun sana hangi yemek hakkinda yardimci olabilirim?",
        "Tesekkurler, iyiyim! Bir yemek hakkinda soru sormak ister misin? Ornegin kalori, besin degeri veya diyet uygunlugu.",
    ]),
    # Teşekkür
    (re.compile(r"(te[sş]ekk[uü]r|sa[gğ][ ]?ol|eyvallah|eyv|tsk|thanks|thx)", re.I), [
        "Rica ederim! Baska bir sorun olursa yardimci olmaktan mutluluk duyarim.",
        "Ne demek, her zaman! Baska merak ettigin bir sey var mi?",
        "Rica ederim! Afiyet olsun!",
    ]),
    # Hoşçakal
    (re.compile(r"(ho[sş][cç]a ?kal|g[oö]r[uü][sş][uü]r[uü]z|bye|bay bay|iyi geceler|iyi ak[sş]amlar|ho[sş][cç]akal)", re.I), [
        "Gorusuruz! Saglikli ve afiyetle ye!",
        "Hosca kal! Iyi beslenmeyi unutma!",
        "Gorusuruz! Herhangi bir soru olursa yine beklerim.",
    ]),
    # Ne yapabilirsin / Yardım
    (re.compile(r"(ne yapabilirsin|yardim|yard[ıi]m|help|neler biliyorsun|ne biliyorsun|komutlar|ne sorabilir)", re.I), [
        "Sana su konularda yardimci olabilirim:\n"
        "- Kalori sorgulama: 'Baklava kac kalori?'\n"
        "- Besin degerleri: 'Adana Kebap protein degeri'\n"
        "- Diyet uygunlugu: 'Mercimek Corbasi diyete uygun mu?'\n"
        "- Karsilastirma: 'Baklava mi Sutlac mi?'\n"
        "- Saglik bilgisi: 'Imam Bayildi saglik faydalari'\n"
        "- Bolge bilgisi: 'Cig Kofte nereye ozgu?'\n"
        "- Alerjen uyarisi: 'Baklava alerjen iceriyor mu?'\n"
        "- Kategori: 'Kunefe ne tur bir yemek?'\n"
        "- En iyi secim: 'En dusuk kalorili tatli hangisi?'\n\n"
        "150 Turk yemegi hakkinda bilgi verebilirim!",
    ]),
    # Kim/ne sin
    (re.compile(r"(kimsin|nesin|sen kimsin|kendin[ie]? tan[ıi]t|ad[ıi]n ne)", re.I), [
        "Ben Turk Mutfagi Beslenme Asistaniyim! 150 Turk yemegi hakkinda kalori, besin degeri, diyet uygunlugu gibi bilgiler verebilirim. Tamamen yerel calisiyorum, internete ihtiyacim yok.",
        "Turk Mutfagi Saglikli Beslenme Chatbot'uyum. Bana herhangi bir Turk yemegi hakkinda soru sorabilirsin!",
    ]),
    # Evet / Hayır (tek başına)
    (re.compile(r"^(evet|hay[ıi]r|yok|ok|tamam|olur|peki)$", re.I), [
        "Anladim! Bir yemek hakkinda soru sormak istersen buradayim. Ornegin: 'Baklava kac kalori?' veya 'En saglikli corba hangisi?'",
    ]),
    # Günaydın / İyi günler
    (re.compile(r"(g[uü]nayd[ıi]n|iyi g[uü]nler|iyi sabahlar)", re.I), [
        "Gunaydin! Bugun kahvaltida ne yedin? Kalori veya besin degerini sorgulayabilirim!",
        "Iyi gunler! Turk mutfagi hakkinda bir soru sormak ister misin?",
    ]),
    # Emoji / Kısa tepkiler
    (re.compile(r"^[^\w\s]{1,5}$"), [
        "Merak ettigin bir Turk yemegi var mi? Sana kalori, besin degeri veya diyet bilgisi verebilirim!",
    ]),
    # Konu dışı sorular (hava, spor, politika vs.)
    (re.compile(r"(hava.*(nas[ıi]l|durumu)|saat ka[cç]|bug[uü]n.*(g[uü]n|tarih)|futbol|ma[cç]|film|dizi|m[uü]zik|[sş]ark[ıi]|oyun|politika|se[cç]im|ekonomi|dolar|euro|bitcoin)", re.I), [
        "Bu konuda bilgim yok, ben bir beslenme asistaniyim. Ama Turk yemekleri hakkinda her seyi sorabilirsn! Ornegin: 'En saglikli corba hangisi?'",
        "Bu benim uzmanlik alanim degil ama yemek konusunda uzmanim! Bir Turk yemegi hakkinda soru sormak ister misin?",
    ]),
]


def _check_casual(text: str) -> Optional[str]:
    """Günlük sohbet kalıplarını kontrol eder. Eşleşirse rastgele bir yanıt döner."""
    stripped = text.strip()
    for pattern, responses in CASUAL_PATTERNS:
        if pattern.search(stripped):
            return random.choice(responses)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Ana ChatBot Sınıfı
# ──────────────────────────────────────────────────────────────────────────────
class ChatBot:
    def __init__(self, use_mt5: bool = True, use_rag: bool = True):
        self.db = DishDatabase()
        self.router = IntentRouter(self.db)
        self.mt5: Optional[MT5Generator] = None
        self.rag: Optional[RAGEngine] = None

        if use_rag:
            try:
                self.rag = RAGEngine()
                print("[OK] RAG motoru hazir.")
            except Exception as e:
                print(f"[!] RAG yuklenemedi: {e}")

        if use_mt5 and MODEL_PATH.exists():
            try:
                self.mt5 = MT5Generator()
                print(f"[OK] mT5 modeli yuklendi ({self.mt5.device})")
            except Exception as e:
                print(f"[!] mT5 yuklenemedi, sablon modunda calisilacak: {e}")

    def chat(self, question: str) -> dict:
        """
        Cevapla birlikte metadata dondurur:
        {reply, source, input_tokens, output_tokens, rag_docs}
        """
        if not question.strip():
            return self._wrap("Lutfen bir soru sorun.", "system", 0, 0, 0)

        casual = _check_casual(question)
        if casual:
            return self._wrap(casual, "pattern", 0, 0, 0)

        pq = self.router.parse(question)

        if pq.intent == "tarif":
            return self._handle_tarif(pq)

        if pq.intent == "oneri_iste":
            return self._handle_oneri_iste(pq)

        if pq.intent == "en_dusuk_kalori":
            return self._wrap(self._handle_min_kalori(pq), "database", 0, 0, 0)
        if pq.intent == "en_yuksek_protein":
            return self._wrap(self._handle_max_protein(pq), "database", 0, 0, 0)

        if pq.intent == "icerik":
            return self._handle_icerik_sorusu(pq)

        if pq.intent == "karsilastirma":
            return self._handle_karsilastirma(pq)

        result = self._rag_llm_pipeline(question, pq)
        if result:
            return result

        if pq.dishes:
            template_fn = TEMPLATE_MAP.get(pq.intent, _template_bilgi)
            return self._wrap(template_fn(pq.dishes[0]), "template_fallback", 0, 0, 0)

        return self._wrap(
            random.choice([
                "Bu konuda bilgim yok ama Turk yemekleri hakkinda her seyi sorabilirsin! "
                "Ornegin: 'Baklava kac kalori?' veya 'Mercimek Corbasi diyete uygun mu?'",
                "Hmm, bunu tam anlayamadim. Ben bir beslenme asistaniyim. "
                "Bir yemek adi belirterek soru sorarsan daha iyi yardimci olabilirim!",
                "Bu soruyu cevaplayamiyorum ama 150 Turk yemegi hakkinda "
                "kalori, besin degeri, diyet, alerjen gibi bilgiler verebilirim. Ne merak ediyorsun?",
            ]),
            "fallback", 0, 0, 0,
        )

    @staticmethod
    def _wrap(reply: str, source: str, input_tokens: int, output_tokens: int, rag_docs: int) -> dict:
        return {
            "reply": reply,
            "source": source,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "rag_docs": rag_docs,
        }

    # ── Alt işleyiciler ──────────────────────────────────────────────────

    def _build_llm_prompt(self, question: str, pq: ParsedQuery, rag_context: str) -> str:
        """Kisa ve odakli prompt olusturur - mT5-small icin optimize."""

        if pq.dishes:
            d = pq.dishes[0]
            context = (
                f"{d.display_name}: {d.calories_per_100g} kcal/100g, "
                f"{d.protein_g}g protein, {d.fat_g}g yag, {d.carb_g}g karbonhidrat, {d.fiber_g}g lif. "
                f"Porsiyon {d.portion_size} {d.portion_calories} kcal. "
                f"{d.diet_suitability} {d.health_tips}"
            )
        elif rag_context:
            context = rag_context[:300]
        else:
            context = ""

        if context:
            return f"baglam: {context} soru: {question}"
        return question

    def _post_process(self, raw: str, pq: ParsedQuery) -> str:
        """mT5 ciktisini daha dogal/sohbet tarzi hale getirir."""
        raw = raw.strip()
        dish_name = pq.dishes[0].display_name if pq.dishes else ""

        OPENERS = {
            "kalori": [
                f"{dish_name} hakkinda soyliyim, ",
                f"Merak ettigin {dish_name} icin bakalim: ",
                f"{dish_name} icin bilgiler soyle: ",
            ],
            "besin": [
                f"{dish_name} besin degerleri acisindan soyle: ",
                f"Bakalim {dish_name} ne iceriyor: ",
            ],
            "diyet": [
                f"Diyet acisindan {dish_name} icin sunu soyleyebilirim: ",
                f"{dish_name} ve diyet iliskisine bakalim: ",
            ],
            "saglik": [
                f"Saglik acisindan {dish_name} icin su bilgileri verebilirim: ",
                f"{dish_name} icin saglik notlari: ",
            ],
            "icerik": [
                f"{dish_name} icerigi hakkinda sunu soyleyebilirim: ",
                f"{dish_name} malzemeleri ve yapilisi acisindan: ",
                f"Bakalim {dish_name} icin ne kullaniliyor: ",
            ],
            "genel": [
                f"{dish_name} hakkinda bildiklerimi anlatayim: ",
                f"Bakalim {dish_name} neymiş: ",
            ],
        }

        CLOSERS = [
            " Baska merak ettigin bir sey var mi?",
            " Afiyet olsun!",
            " Daha fazla bilgi istersen sor!",
            " Saglikli gunler dilerim!",
            "",
            "",
        ]

        openers = OPENERS.get(pq.intent, OPENERS["genel"])
        opener = random.choice(openers) if dish_name else ""
        closer = random.choice(CLOSERS)

        return f"{opener}{raw}{closer}"

    def _rag_llm_pipeline(self, question: str, pq: ParsedQuery) -> Optional[dict]:
        """
        Ana RAG + LLM pipeline'i.
        1. RAG'dan ilgili dokumanlari cek
        2. Bulunan yemek verisiyle birlestir
        3. mT5'e gonder, dogal dil cevabi uret
        4. Post-processing ile sohbet tarzi yap
        5. Token ve kaynak metadata'si dondur
        """
        if not self.mt5:
            return None

        rag_context = ""
        rag_doc_count = 0
        if self.rag:
            hits = self.rag.query(question, n_results=3)
            good_hits = [h for h in hits if h["distance"] <= 0.70] if hits else []

            if not good_hits and not pq.dishes:
                if hits and hits[0]["distance"] <= 0.85:
                    good_hits = hits[:1]
                else:
                    return None

            rag_doc_count = len(good_hits)
            if good_hits:
                if pq.dishes:
                    extra = [h for h in good_hits if h["id"] != pq.dishes[0].id]
                    if extra:
                        rag_context = extra[0]["document"][:200]
                else:
                    rag_context = good_hits[0]["document"][:300]

        prompt = self._build_llm_prompt(question, pq, rag_context)

        input_ids = self.mt5.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        input_token_count = input_ids["input_ids"].shape[1]

        answer = self.mt5.generate(prompt, max_length=200)

        if answer and len(answer.strip()) > 10:
            output_token_count = len(self.mt5.tokenizer.encode(answer))
            processed = self._post_process(answer, pq)
            return self._wrap(processed, "rag_llm", input_token_count, output_token_count, rag_doc_count)

        return None

    def _handle_tarif(self, pq: ParsedQuery) -> dict:
        """Tarif isteklerini web scraping ile cevaplar."""
        if pq.dishes:
            dish_name = pq.dishes[0].display_name
            dish_id = pq.dishes[0].id
        else:
            dish_name = re.sub(
                r"(tarif[ie]?|nas[ıi]l yap[ıi]l[ıi]r|malzeme|yap[ıi]l[ıi][sş][ıi]|"
                r"pi[sş]ir|haz[ıi]rla|yemek yap|nedir|bana|ver|soyle|söyle)",
                "", pq.raw_text, flags=re.IGNORECASE
            ).strip(" ?.,!")
            dish_id = None

        if not dish_name or len(dish_name) < 2:
            return self._wrap(
                "Hangi yemegin tarifini istiyorsun? Ornegin: 'Baklava tarifi' veya 'Mercimek corbasi nasil yapilir?'",
                "system", 0, 0, 0,
            )

        recipe = get_recipe(dish_name, dish_id)
        if not recipe:
            return self._wrap(
                f"'{dish_name}' tarifini su an bulamadim. Farkli bir isimle tekrar deneyebilir misin?",
                "scraper", 0, 0, 0,
            )

        return self._wrap(self._format_recipe(recipe), "scraper", 0, 0, 0)

    @staticmethod
    def _format_recipe(recipe: Recipe) -> str:
        """Recipe objesini chat mesaji formatina cevirir."""
        parts = [f"{recipe.title}\n"]

        meta = []
        if recipe.servings:
            meta.append(f"{recipe.servings} kisilik")
        if recipe.prep_time:
            meta.append(f"Hazirlama: {recipe.prep_time}")
        if recipe.cook_time:
            meta.append(f"Pisirme: {recipe.cook_time}")
        if recipe.calories:
            meta.append(f"{recipe.calories}")
        if meta:
            parts.append(" | ".join(meta) + "\n")

        if recipe.ingredients:
            parts.append("Malzemeler:")
            for ing in recipe.ingredients:
                parts.append(f"  - {ing}")
            parts.append("")

        if recipe.steps:
            parts.append("Yapilisi:")
            for i, step in enumerate(recipe.steps, 1):
                parts.append(f"  {i}. {step}")

        if recipe.source_url:
            parts.append(f"\nKaynak: {recipe.source_url}")

        return "\n".join(parts)

    def _handle_oneri_iste(self, pq: ParsedQuery) -> dict:
        """'Bana X onerir misin' turundeki acik uclu sorgulari RAG + scraper ile cevaplar."""
        if not self.rag:
            return self._wrap("Oneri sistemi su an kullanilabilir degil.", "system", 0, 0, 0)

        hits = self.rag.query(pq.raw_text, n_results=5)
        good_hits = [h for h in hits if h["distance"] <= 0.75] if hits else []

        if not good_hits:
            return self._wrap(
                "Bu konuda bir oneri bulamadim. Daha spesifik sorabilir misin? "
                "Ornegin: 'Hafif bir tatli onerir misin?' veya 'Diyet icin corba onerir misin?'",
                "rag_llm", 0, 0, 0,
            )

        top_dish_id = good_hits[0]["id"]
        top_dish = self.db.get(top_dish_id)
        top_name = good_hits[0]["display_name"]

        intro_lines = []
        if top_dish:
            intro_lines.append(
                f"Sana {top_name} oneriyorum! "
                f"{top_dish.calories_per_100g} kcal/100g, {top_dish.diet_suitability}"
            )
        else:
            intro_lines.append(f"Sana {top_name} oneriyorum!")

        if len(good_hits) > 1:
            others = [h["display_name"] for h in good_hits[1:3]]
            intro_lines.append(f"Bunlarin disinda {', '.join(others)} da deneyebilirsin.")

        recipe = get_recipe(top_name, top_dish_id)
        if recipe and recipe.ingredients:
            intro_lines.append(f"\nIstersen tarifini de vereyim:")
            intro_lines.append(self._format_recipe(recipe))

        return self._wrap(
            "\n".join(intro_lines),
            "rag_scraper",
            0, 0, len(good_hits),
        )

    def _handle_min_kalori(self, pq: ParsedQuery) -> str:
        d = self.db.lowest_calorie(pq.category_hint)
        if not d:
            return "Bu kategoride yemek bulunamadı."
        cat_text = f" ({pq.category_hint} kategorisinde)" if pq.category_hint else ""
        return (
            f"En düşük kalorili yemek{cat_text}: {d.display_name} — "
            f"{d.calories_per_100g} kcal/100g. "
            f"Porsiyon ({d.portion_size}): {d.portion_calories} kcal."
        )

    def _handle_max_protein(self, pq: ParsedQuery) -> str:
        d = self.db.highest_protein(pq.category_hint)
        if not d:
            return "Bu kategoride yemek bulunamadı."
        cat_text = f" ({pq.category_hint} kategorisinde)" if pq.category_hint else ""
        return (
            f"En yüksek proteinli yemek{cat_text}: {d.display_name} — "
            f"{d.protein_g}g protein/100g. "
            f"Kalori: {d.calories_per_100g} kcal/100g."
        )

    _INGREDIENT_RE = re.compile(
        r"(\bya[gğ][ıi]?\b|\bun\b|\b[sş]eker\b|\btuz\b|\bsu[tü]\b(?!la)|"
        r"\byumurta\b|\btereya[gğ]\w*\b|\bsade\s*ya[gğ]\b|\bzeytinya[gğ]\w*\b|"
        r"\bmalzeme\b|\bi[cç]eri[gğ]\b|\bi[cç]ine\b|\bkullan[ıi]l\w*\b|\bkonul\w*\b|"
        r"\beklen\w*\b|\bkat[ıi]l\w*\b|\bkoy\b|\bpi[sş]ir\w*\b|\bkaynat\w*\b|"
        r"\bkavur\w*\b|\bk[ıi]zart\w*\b|\bha[sş]la\w*\b|\bf[ıi]r[ıi]n\w*\b|"
        r"\bhamur\b|\bsos\b|\bbah?arat\b|\btar[cç][ıi]n\b|\bvanilya\b|\bkakao\b|"
        r"\bkrema\b|\bni[sş]asta\b|\birmik\b(?!.*helva)|"
        r"\b[oö]l[cç][uü]\b|\bmiktar\b|\bka[cç]\s*(gram|bardak|ka[sş][ıi]k)|\bderece\b)",
        re.IGNORECASE,
    )

    def _handle_karsilastirma(self, pq: ParsedQuery) -> dict:
        if len(pq.dishes) >= 2:
            return self._wrap(_template_karsilastirma(pq.dishes[0], pq.dishes[1]), "database", 0, 0, 0)

        if len(pq.dishes) == 1 and self._INGREDIENT_RE.search(pq.raw_text):
            pq.intent = "icerik"
            return self._handle_icerik_sorusu(pq)

        if len(pq.dishes) == 1:
            return self._wrap(
                f"{pq.dishes[0].display_name} bilgisi mevcut ama karsilastirma icin "
                f"ikinci bir yemek belirtin. Ornek: '{pq.dishes[0].display_name} mi Baklava mi?'",
                "database", 0, 0, 0,
            )

        if self.mt5:
            return self._wrap(self.mt5.generate(f"karsilastirma: {pq.raw_text}"), "rag_llm", 0, 0, 0)

        return self._wrap(
            "Karsilastirma icin iki yemek adi belirtin. Ornek: 'Baklava mi Sutlac mi daha az kalorili?'",
            "system", 0, 0, 0,
        )

    def _handle_icerik_sorusu(self, pq: ParsedQuery) -> dict:
        """Tek yemek + malzeme/icerik sorusu: tarif verisinden dogrudan cevap uret."""
        dish = pq.dishes[0] if pq.dishes else None
        dish_name = dish.display_name if dish else ""

        if not dish:
            cleaned = re.sub(
                r"(nas[ıi]l|yap[ıi]l[ıi]r|kullan[ıi]l[ıi]r|konul?ur|m[ıiuü]\b|"
                r"yoksa|mi\b|mu\b|hangisi|daha|iyi)",
                "", pq.raw_text, flags=re.IGNORECASE,
            ).strip(" ?.,!")
            d = self.db.find_by_name(cleaned)
            if d:
                dish = d
                dish_name = d.display_name

        recipe = get_recipe(dish_name, dish.id if dish else None) if dish_name else None

        if not recipe or not recipe.ingredients:
            if dish:
                return self._wrap(
                    f"{dish_name} tarifine su an ulasamadim ama bildigim kadariyla "
                    f"{dish.health_tips}",
                    "scraper", 0, 0, 0,
                )
            return self._wrap(
                "Bu soruyu cevaplayabilmem icin bir yemek adi belirtir misin?",
                "system", 0, 0, 0,
            )

        _STOP_WORDS = {
            "mi", "mu", "mu", "nasil", "yapilir", "kullanilir", "konulur",
            "hangisi", "daha", "iyi", "yoksa", "kullanilmali", "tarifinde",
            "tarifine", "tarifi", "yaparken", "yapiminda", "icin", "ile",
            "bir", "bu", "var", "yok", "ise", "olan", "kadar", "gibi",
            "veya", "ama", "icinde", "uzerine", "altinda", "nedir",
        }

        q_lower = _ascii_fold(pq.raw_text)
        ingredients_lower = [_ascii_fold(ing) for ing in recipe.ingredients]
        ingredients_text = "\n".join(f"  - {ing}" for ing in recipe.ingredients)
        dish_ascii = _ascii_fold(dish_name)

        raw_kws = re.findall(r"\b([a-z]{3,})\b", q_lower)
        keywords = [
            kw for kw in raw_kws
            if kw not in _STOP_WORDS and kw not in dish_ascii
        ]

        found_in_recipe: list[tuple[str, str]] = []
        not_found: list[str] = []
        seen_ingredients: set[str] = set()

        for kw in keywords:
            matched = False
            for i, il in enumerate(ingredients_lower):
                if kw in il:
                    orig = recipe.ingredients[i]
                    if orig not in seen_ingredients:
                        found_in_recipe.append((kw, orig))
                        seen_ingredients.add(orig)
                    matched = True
                    break
            if not matched:
                not_found.append(kw)

        parts = [f"{dish_name} tarifine baktim."]

        if found_in_recipe and not_found:
            found_str = ", ".join(f[1] for f in found_in_recipe)
            not_str = ", ".join(not_found)
            parts.append(
                f"Tarife gore {found_str} kullaniliyor. "
                f"Ancak {not_str} tarifde yer almiyor."
            )
        elif found_in_recipe:
            found_str = ", ".join(f[1] for f in found_in_recipe)
            parts.append(f"Evet, tarife gore {found_str} kullaniliyor.")
        elif not_found:
            not_str = ", ".join(not_found)
            parts.append(f"{not_str} bu tarifde gecmiyor.")
        else:
            parts.append(f"\nMalzeme listesi:\n{ingredients_text}")

        if recipe.steps and found_in_recipe:
            relevant_steps = []
            for step in recipe.steps[:8]:
                step_lower = _ascii_fold(step)
                if any(kw in step_lower for kw, _ in found_in_recipe):
                    relevant_steps.append(step)
            if relevant_steps:
                parts.append(f"\nTarifteki ilgili adim: {relevant_steps[0]}")

        parts.append(f"\n(Kaynak: {recipe.source_url})")
        return self._wrap("\n".join(parts), "scraper", 0, 0, 0)


# ──────────────────────────────────────────────────────────────────────────────
# CLI test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("Chatbot yükleniyor...")
    bot = ChatBot(use_mt5="--no-mt5" not in sys.argv)
    print("Hazır! Çıkmak için 'q' yazın.\n")

    while True:
        try:
            q = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("q", "quit", "exit", "çık"):
            break
        answer = bot.chat(q)
        print(f"Bot: {answer}\n")
