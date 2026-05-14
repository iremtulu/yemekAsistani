"""
turk_yemekleri.json'dan mT5 eğitim veri seti üretir.
150 yemek × zengin şablonlar → 10.000+ satır (input_text, target_text)

Etiketler: kalori, diyet, bilgi, öneri, sağlık, kategori, besin, alerjen, bölge, karşılaştırma
"""

import argparse
import csv
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent / "Backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from mt5_input_format import build_mt5_input


@dataclass
class DishFacts:
    id: str
    name: str
    category: str = ""
    cal100: int = 0
    portion_size: str = ""
    portion_cal: int = 0
    protein: float = 0.0
    fat: float = 0.0
    carb: float = 0.0
    fiber: float = 0.0
    diet_level: str = ""
    diet_reason: str = ""
    health_tips: str = ""
    allergens: List[str] = field(default_factory=list)
    region: str = ""


def _ns(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _mt5_input_row(d: DishFacts, intent: str, soru: str, target: str) -> dict:
    return {
        "input_text": build_mt5_input(
            intent,
            yemek=d.name,
            kalori_100g=d.cal100,
            protein=d.protein,
            yag=d.fat,
            karbonhidrat=d.carb,
            soru=soru,
        ),
        "target_text": _ns(target),
    }


def load_dishes(path: Path) -> List[DishFacts]:
    data = json.loads(path.read_text(encoding="utf-8"))
    dishes: List[DishFacts] = []
    for item in data:
        diet_text = (item.get("diet_suitability") or "").strip()
        diet_level = ""
        diet_reason = ""
        if diet_text:
            m = re.match(r"^(Çok Yüksek|Yüksek|Orta-Yüksek|Orta|Düşük-Orta|Düşük)[.\s-]+(.*)$", diet_text)
            if m:
                diet_level = m.group(1)
                diet_reason = m.group(2).strip()
            else:
                mm = re.search(r"(Çok Yüksek|Yüksek|Orta|Düşük)", diet_text)
                diet_level = mm.group(1) if mm else ""
                diet_reason = diet_text

        dishes.append(DishFacts(
            id=item.get("id", ""),
            name=(item.get("display_name") or "").strip(),
            category=(item.get("category") or "").strip(),
            cal100=int(item.get("calories_per_100g", 0) or 0),
            portion_size=(item.get("portion_size") or "").strip(),
            portion_cal=int(item.get("portion_calories", 0) or 0),
            protein=float(item.get("protein_g", 0) or 0),
            fat=float(item.get("fat_g", 0) or 0),
            carb=float(item.get("carb_g", 0) or 0),
            fiber=float(item.get("fiber_g", 0) or 0),
            diet_level=diet_level,
            diet_reason=diet_reason,
            health_tips=(item.get("health_tips") or "").strip(),
            allergens=item.get("allergens", []),
            region=(item.get("region") or "").strip(),
        ))
    return [d for d in dishes if d.name]


# ── Per-dish QA generators ──────────────────────────────────────────────────

def gen_kalori(d: DishFacts, rng: random.Random) -> List[dict]:
    rows = []
    if d.cal100:
        questions = [
            f"{d.name} kaç kalori?",
            f"{d.name} 100 gramında kaç kalori var?",
            f"{d.name} kalori değeri nedir?",
            f"100 gram {d.name} kaç kalori içerir?",
        ]
        answer = f"{d.name} 100 gramda yaklaşık {d.cal100} kalori içerir."
        if d.portion_cal and d.portion_size:
            answer += f" Bir porsiyon ({d.portion_size}) yaklaşık {d.portion_cal} kaloridir."
        for q in questions:
            rows.append(_mt5_input_row(d, "kalori", q, answer))

    if d.portion_cal:
        pq = [
            f"{d.name} bir porsiyonu kaç kalori?",
            f"Bir porsiyon {d.name} kaç kalori?",
        ]
        pa = f"{d.name} bir porsiyon ({d.portion_size}) yaklaşık {d.portion_cal} kaloridir."
        if d.cal100:
            pa += f" 100 gramda ise {d.cal100} kalori içerir."
        for q in pq:
            rows.append(_mt5_input_row(d, "kalori", q, pa))
    return rows


def gen_diyet(d: DishFacts, rng: random.Random) -> List[dict]:
    if not d.diet_level:
        return []
    rows = []
    questions = [
        f"{d.name} diyete uygun mu?",
        f"{d.name} diyet yaparken yenir mi?",
        f"{d.name} kilo aldırır mı?",
        f"{d.name} zayıflamak isteyenler tüketebilir mi?",
    ]
    answer = f"{d.name} için diyet uygunluğu: {d.diet_level}."
    if d.diet_reason:
        answer += f" {d.diet_reason}"
    if d.health_tips:
        answer += f" Öneri: {d.health_tips}"

    for q in questions:
        rows.append(_mt5_input_row(d, "diyet", q, answer))
    return rows


def gen_bilgi(d: DishFacts, rng: random.Random) -> List[dict]:
    rows = []
    questions = [
        f"{d.name} hakkında bilgi verir misin?",
        f"{d.name} nedir?",
        f"{d.name} nasıl bir yemektir?",
    ]
    parts = [f"{d.name}"]
    if d.category:
        parts.append(f"{d.category} kategorisinde yer alan bir Türk yemeğidir.")
    if d.region and d.region != "Genel":
        parts.append(f"{d.region} bölgesine aittir.")
    if d.cal100:
        parts.append(f"100 gramda {d.cal100} kalori içerir.")
    if d.portion_cal and d.portion_size:
        parts.append(f"Bir porsiyon ({d.portion_size}) yaklaşık {d.portion_cal} kaloridir.")
    if d.diet_level:
        parts.append(f"Diyet uygunluğu: {d.diet_level}.")

    answer = " ".join(parts)
    for q in questions:
        rows.append(_mt5_input_row(d, "bilgi", q, answer))
    return rows


def gen_oneri(d: DishFacts, rng: random.Random) -> List[dict]:
    if not d.health_tips:
        return []
    rows = []
    questions = [
        f"{d.name} için sağlıklı tüketim önerileri nelerdir?",
        f"{d.name} yerken neye dikkat etmeliyim?",
        f"{d.name} tüketirken nelere dikkat edeyim?",
        f"{d.name} nasıl daha sağlıklı tüketilebilir?",
    ]
    answer = f"{d.name} için öneri: {d.health_tips}"
    if d.diet_level:
        answer += f" Diyet uygunluğu: {d.diet_level}."

    for q in questions:
        rows.append(_mt5_input_row(d, "oneri", q, answer))
    return rows


def gen_saglik(d: DishFacts, rng: random.Random) -> List[dict]:
    rows = []
    questions = [
        f"{d.name} sağlıklı mıdır?",
        f"{d.name} ne sıklıkla tüketilmeli?",
        f"{d.name} sağlığa faydalı mı?",
    ]
    parts = []
    if d.diet_level:
        parts.append(f"{d.name} diyet uygunluğu: {d.diet_level}.")
    if d.diet_reason:
        parts.append(d.diet_reason)
    if d.health_tips:
        parts.append(f"Sağlık önerisi: {d.health_tips}")
    if d.allergens:
        parts.append(f"Alerjen uyarısı: {', '.join(d.allergens)}.")

    if not parts:
        return []
    answer = " ".join(parts)
    for q in questions:
        rows.append(_mt5_input_row(d, "saglik", q, answer))
    return rows


def gen_kategori(d: DishFacts, rng: random.Random) -> List[dict]:
    if not d.category:
        return []
    rows = []
    questions = [
        f"{d.name} hangi kategoriye girer?",
        f"{d.name} hangi tür yemektir?",
        f"{d.name} ne çeşit bir yemektir?",
    ]
    answer = f"{d.name} {d.category} kategorisinde yer alır."
    if d.region and d.region != "Genel":
        answer += f" {d.region} bölgesine özgü bir yemektir."
    for q in questions:
        rows.append(_mt5_input_row(d, "kategori", q, answer))
    return rows


def gen_besin(d: DishFacts, rng: random.Random) -> List[dict]:
    rows = []
    if d.protein or d.fat or d.carb:
        questions = [
            f"{d.name} besin değerleri nedir?",
            f"{d.name} protein, yağ ve karbonhidrat oranı nedir?",
            f"100 gram {d.name} ne kadar protein içerir?",
            f"{d.name} makro besin değerleri nelerdir?",
        ]
        parts = [f"{d.name} 100 gramda:"]
        if d.protein:
            parts.append(f"{d.protein}g protein,")
        if d.fat:
            parts.append(f"{d.fat}g yağ,")
        if d.carb:
            parts.append(f"{d.carb}g karbonhidrat")
        if d.fiber:
            parts.append(f"ve {d.fiber}g lif içerir.")
        else:
            parts[-1] = parts[-1].rstrip(",") + " içerir."
        if d.cal100:
            parts.append(f"Toplam kalori: {d.cal100} kcal/100g.")

        answer = " ".join(parts)
        for q in questions:
            rows.append(_mt5_input_row(d, "besin", q, answer))
    return rows


def gen_alerjen(d: DishFacts, rng: random.Random) -> List[dict]:
    rows = []
    questions = [
        f"{d.name} alerjen içerir mi?",
        f"{d.name} hangi alerjenleri içerir?",
    ]
    if d.allergens:
        answer = f"{d.name} şu alerjenleri içerir: {', '.join(d.allergens)}. Alerjisi olan kişilerin dikkatli olması gerekir."
    else:
        answer = f"{d.name} bilinen yaygın alerjenleri içermez. Ancak bireysel hassasiyetlere dikkat edilmelidir."
    for q in questions:
        rows.append(_mt5_input_row(d, "alerjen", q, answer))
    return rows


def gen_bolge(d: DishFacts, rng: random.Random) -> List[dict]:
    if not d.region:
        return []
    rows = []
    questions = [
        f"{d.name} hangi bölgeye aittir?",
        f"{d.name} nereye özgü bir yemektir?",
    ]
    if d.region == "Genel":
        answer = f"{d.name} Türk mutfağının genelinde yaygın olarak tüketilen bir yemektir."
    else:
        answer = f"{d.name} {d.region} bölgesine özgü geleneksel bir Türk yemeğidir."
    if d.category:
        answer += f" {d.category} kategorisindedir."
    for q in questions:
        rows.append(_mt5_input_row(d, "bolge", q, answer))
    return rows


# ── Comparison QA generators ────────────────────────────────────────────────

def gen_comparisons(dishes: List[DishFacts], rng: random.Random, n: int) -> List[dict]:
    rows: List[dict] = []
    used: set = set()
    topics = ["diyet", "kalori_100g", "kalori_portion", "protein", "lif"]
    max_attempts = max(5000, n * 30)
    attempts = 0

    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        a, b = rng.sample(dishes, 2)
        topic = rng.choice(topics)
        key = (min(a.id, b.id), max(a.id, b.id), topic)
        if key in used:
            continue
        used.add(key)

        qa = _make_comparison(a, b, topic, rng)
        if qa:
            rows.append(qa)
    return rows


def _make_comparison(a: DishFacts, b: DishFacts, topic: str, rng: random.Random) -> Optional[dict]:
    if topic == "diyet" and a.diet_level and b.diet_level:
        rank = {"Düşük": 0, "Düşük-Orta": 1, "Orta": 2, "Orta-Yüksek": 3, "Yüksek": 4, "Çok Yüksek": 5}
        ar, br = rank.get(a.diet_level, -1), rank.get(b.diet_level, -1)
        if ar < 0 or br < 0:
            return None
        better = a if ar > br else b if br > ar else None
        inp = rng.choice([
            f"{a.name} mı {b.name} mı diyete daha uygun?",
            f"Diyet için {a.name} mi {b.name} mi tercih edilmeli?",
            f"{a.name} ile {b.name} arasında hangisi daha sağlıklı?",
        ])
        conclusion = f"Daha uygun: {better.name}." if better else "İkisi de benzer seviyede."
        target = f"{a.name} diyet uygunluğu: {a.diet_level}. {b.name} diyet uygunluğu: {b.diet_level}. {conclusion}"
        return _mt5_input_row(a, "karsilastirma", inp, target)

    if topic == "kalori_100g" and a.cal100 and b.cal100:
        better = a if a.cal100 < b.cal100 else b if b.cal100 < a.cal100 else None
        inp = rng.choice([
            f"{a.name} mı {b.name} mı daha az kalorili?",
            f"100 gramda {a.name} ve {b.name} kalori karşılaştırması",
        ])
        conclusion = f"Daha düşük kalorili: {better.name}." if better else "Kalori değerleri eşit."
        target = f"{a.name}: {a.cal100} kcal/100g. {b.name}: {b.cal100} kcal/100g. {conclusion}"
        return _mt5_input_row(a, "karsilastirma", inp, target)

    if topic == "kalori_portion" and a.portion_cal and b.portion_cal:
        better = a if a.portion_cal < b.portion_cal else b if b.portion_cal < a.portion_cal else None
        inp = rng.choice([
            f"Porsiyon bazında {a.name} mı {b.name} mı daha hafif?",
            f"{a.name} ve {b.name} porsiyon kalorisi hangisi az?",
        ])
        conclusion = f"Porsiyon bazında daha hafif: {better.name}." if better else "Porsiyon kalorileri eşit."
        target = f"{a.name} porsiyon: {a.portion_cal} kcal. {b.name} porsiyon: {b.portion_cal} kcal. {conclusion}"
        return _mt5_input_row(a, "karsilastirma", inp, target)

    if topic == "protein" and a.protein and b.protein:
        better = a if a.protein > b.protein else b if b.protein > a.protein else None
        inp = rng.choice([
            f"{a.name} mı {b.name} mı daha çok protein içerir?",
            f"Protein bakımından {a.name} ve {b.name} hangisi daha iyi?",
        ])
        conclusion = f"Daha yüksek proteinli: {better.name}." if better else "Protein oranları eşit."
        target = f"{a.name}: {a.protein}g protein/100g. {b.name}: {b.protein}g protein/100g. {conclusion}"
        return _mt5_input_row(a, "karsilastirma", inp, target)

    if topic == "lif" and a.fiber and b.fiber:
        better = a if a.fiber > b.fiber else b if b.fiber > a.fiber else None
        inp = rng.choice([
            f"{a.name} mı {b.name} mı daha çok lif içerir?",
            f"Lif bakımından {a.name} ve {b.name} hangisi daha zengin?",
        ])
        conclusion = f"Daha lifli: {better.name}." if better else "Lif oranları eşit."
        target = f"{a.name}: {a.fiber}g lif/100g. {b.name}: {b.fiber}g lif/100g. {conclusion}"
        return _mt5_input_row(a, "karsilastirma", inp, target)

    return None


# ── Natural question variants (etiketsiz, doğal dil) ────────────────────────

def gen_natural(d: DishFacts, rng: random.Random) -> List[dict]:
    """Etiket prefix'i olmayan dogal soru-cevaplar."""
    rows = []

    if d.cal100:
        rows.append(_mt5_input_row(
            d,
            "genel",
            f"{d.name} kaç kalori?",
            f"{d.name} 100 gramda {d.cal100} kalori içerir."
            + (f" Bir porsiyon ({d.portion_size}) yaklaşık {d.portion_cal} kaloridir." if d.portion_cal else ""),
        ))

    if d.diet_level and d.health_tips:
        rows.append(_mt5_input_row(
            d,
            "genel",
            f"{d.name} sağlıklı mı?",
            f"{d.name} diyet uygunluğu: {d.diet_level}. {d.health_tips}",
        ))

    if d.category:
        rows.append(_mt5_input_row(
            d,
            "genel",
            f"{d.name} ne tür bir yemek?",
            f"{d.name} {d.category} kategorisinde bir Türk yemeğidir."
            + (f" {d.region} bölgesine aittir." if d.region and d.region != "Genel" else ""),
        ))

    if d.protein and d.cal100:
        rows.append(_mt5_input_row(
            d,
            "genel",
            f"{d.name} besleyici mi?",
            f"{d.name} 100 gramda {d.protein}g protein, {d.fat}g yağ, {d.carb}g karbonhidrat içerir. "
            f"Toplam {d.cal100} kcal/100g. "
            + (f"Diyet uygunluğu: {d.diet_level}." if d.diet_level else ""),
        ))

    if d.allergens:
        rows.append(_mt5_input_row(
            d,
            "genel",
            f"{d.name} alerjik reaksiyona neden olabilir mi?",
            f"Evet, {d.name} şu alerjenleri içerir: {', '.join(d.allergens)}. "
            f"Bu maddelere alerjisi olanların dikkatli olması gerekir.",
        ))

    return rows


# ── Main ─────────────────────────────────────────────────────────────────────

def dedupe(rows: List[dict]) -> List[dict]:
    seen: set = set()
    out = []
    for r in rows:
        input_text = (r["input_text"] or "").strip()
        target_text = _ns(r["target_text"])
        key = (input_text, target_text)
        if key not in seen:
            seen.add(key)
            out.append({"input_text": input_text, "target_text": target_text})
    return out


def write_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input_text", "target_text"], quoting=csv.QUOTE_NONNUMERIC)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="turk_yemekleri.json'dan mT5 eğitim CSV'si üretir.")
    ap.add_argument("--json", default=Path("../turk_yemekleri.json"), type=Path)
    ap.add_argument("--output", default=Path("turk_mutfagi_egitim_10k.csv"), type=Path)
    ap.add_argument("--target_rows", type=int, default=10000)
    ap.add_argument("--comparisons", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    dishes = load_dishes(args.json)
    print(f"Yüklenen yemek sayısı: {len(dishes)}")

    all_rows: List[dict] = []

    generators = [gen_kalori, gen_diyet, gen_bilgi, gen_oneri, gen_saglik,
                  gen_kategori, gen_besin, gen_alerjen, gen_bolge, gen_natural]

    for d in dishes:
        for gen in generators:
            all_rows.extend(gen(d, rng))

    per_dish_count = len(all_rows)
    print(f"Per-dish QA satırları: {per_dish_count}")

    comp_rows = gen_comparisons(dishes, rng, n=args.comparisons)
    all_rows.extend(comp_rows)
    print(f"Karşılaştırma satırları: {len(comp_rows)}")

    all_rows = dedupe(all_rows)
    rng.shuffle(all_rows)
    print(f"Dedupe sonrası toplam: {len(all_rows)}")

    if len(all_rows) < args.target_rows:
        need = args.target_rows - len(all_rows)
        extra = gen_comparisons(dishes, rng, n=need + 1000)
        all_rows.extend(extra)
        all_rows = dedupe(all_rows)
        rng.shuffle(all_rows)
        print(f"Ek karşılaştırma sonrası: {len(all_rows)}")

    final = all_rows[:args.target_rows]
    write_csv(args.output, final)

    tags: Dict[str, int] = {}
    for r in final:
        intent_line = r["input_text"].splitlines()[0] if r["input_text"] else ""
        t = intent_line.split(":", 1)[1].strip() if intent_line.startswith("intent:") else "bilinmeyen"
        tags[t] = tags.get(t, 0) + 1

    print(f"\nYazilan satir: {len(final)} -> {args.output}")
    print("\nEtiket dağılımı:")
    for k, v in sorted(tags.items(), key=lambda x: -x[1]):
        pct = v / len(final) * 100
        print(f"  {k}: {v} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
