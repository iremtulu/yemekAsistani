import argparse
import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


CSV_HEADER = ["input_text", "target_text"]


@dataclass
class DessertFacts:
    name: str
    category: Optional[str] = None
    calories_per_100g: Optional[int] = None
    portion_size: Optional[str] = None
    portion_calories: Optional[int] = None
    diet_level: Optional[str] = None  # "Yüksek" | "Orta" | "Düşük"
    diet_reason: Optional[str] = None
    health_tips: Optional[str] = None


def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _normalize_key(s: str) -> str:
    s = s.casefold()
    s = s.replace("ı", "i").replace("İ", "i")
    s = s.replace("ş", "s").replace("ğ", "g").replace("ç", "c").replace("ö", "o").replace("ü", "u")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return _norm_space(s)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_HEADER:
            raise ValueError(f"Unexpected CSV header: {reader.fieldnames} (expected {CSV_HEADER})")
        rows = []
        for r in reader:
            rows.append({"input_text": (r.get("input_text") or "").strip(), "target_text": (r.get("target_text") or "").strip()})
        return rows


def read_json_facts(path: Path) -> Dict[str, DessertFacts]:
    facts: Dict[str, DessertFacts] = {}
    if not path.exists():
        return facts
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data:
        name = (item.get("display_name") or "").strip()
        if not name:
            continue
        key = _normalize_key(name)
        diet_text = (item.get("diet_suitability") or "").strip()
        diet_level = None
        diet_reason = None
        if diet_text:
            m = re.match(r"^(Yüksek|Orta|Düşük)(?:[- ]Yüksek)?\.\s*(.*)$", diet_text)
            if m:
                diet_level = m.group(1)
                diet_reason = m.group(2).strip() or None
            else:
                # Best-effort: find a level token anywhere.
                mm = re.search(r"\b(Yüksek|Orta|Düşük)\b", diet_text)
                if mm:
                    diet_level = mm.group(1)
                    diet_reason = diet_text
                else:
                    diet_reason = diet_text
        facts[key] = DessertFacts(
            name=name,
            category=(item.get("category") or None),
            calories_per_100g=_safe_int(item.get("calories_per_100g")),
            portion_size=(item.get("portion_size") or None),
            portion_calories=_safe_int(item.get("portion_calories")),
            diet_level=diet_level,
            diet_reason=diet_reason,
            health_tips=(item.get("health_tips") or None),
        )
    return facts


def _safe_int(v) -> Optional[int]:
    try:
        if v is None:
            return None
        return int(v)
    except Exception:
        return None


def _extract_dessert_from_input(input_text: str, known_names: Optional[List[str]] = None) -> Optional[str]:
    # Most inputs start with "etiket: {question}"
    if ":" not in input_text:
        return None
    _, q = input_text.split(":", 1)
    q = q.strip()
    if known_names:
        q_cf = q.casefold()
        for name in sorted(known_names, key=len, reverse=True):
            if name and name.casefold() in q_cf:
                return name
    # Capture "... {Tatlı Adı} ..." with Turkish letters and spaces
    # Heuristic: longest Title-like span ending with "Tatlısı"/"Helvası"/etc or just a known-name token.
    m = re.search(
        r"\b([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü ]{2,60}?)\b(?=\s+(kaç|ne|hangi|kilo|diyet|porsiyonu|100|günlük|yerine|sağlıklı|hakkında|nedir|tüketirken|tüketilmeli|şeker|kalori))",
        q,
    )
    if m:
        return _norm_space(m.group(1))
    # Fallback: look for patterns like "Baklava mı" or "Baklava yerine"
    m2 = re.search(r"\b([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü]{2,30}(?:\s+[A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü]{2,30}){0,3})\b", q)
    if m2:
        return _norm_space(m2.group(1))
    return None


def _extract_tag(input_text: str) -> Optional[str]:
    if ":" not in input_text:
        return None
    tag = input_text.split(":", 1)[0].strip()
    return tag if tag else None


def build_facts_from_csv(rows: Iterable[Dict[str, str]], known_names: Optional[List[str]] = None) -> Dict[str, DessertFacts]:
    facts: Dict[str, DessertFacts] = {}
    for r in rows:
        dessert = _extract_dessert_from_input(r["input_text"], known_names=known_names)
        if not dessert:
            continue
        key = _normalize_key(dessert)
        f = facts.get(key) or DessertFacts(name=dessert)

        t = r["target_text"]

        # calories per 100g: "100 gramında 280 kalori" or "100 gramda 280"
        m100 = re.search(r"100\s*gram(?:ında|da|ı)?\s*(?:yaklaşık\s*)?(\d{2,4})\s*kalori", t, re.IGNORECASE)
        if m100:
            f.calories_per_100g = int(m100.group(1))

        # portion calories: "porsiyonu ... 420 kalori" or "Standart porsiyon ... 500 kalori içerir"
        mp = re.search(r"(?:porsiyon\w*|standart porsiyon).*?(\d{2,4})\s*kalori", t, re.IGNORECASE)
        if mp:
            f.portion_calories = int(mp.group(1))

        # portion size text
        mps = re.search(r"(?:porsiyonu|porsiyon)\s*(?:ise)?\s*(?:yaklaşık\s*)?([0-9][^.,]{0,40}?\))", t, re.IGNORECASE)
        if mps:
            f.portion_size = _norm_space(mps.group(1))
        else:
            mps2 = re.search(r"standart porsiyon\s*\(([^)]+)\)", t, re.IGNORECASE)
            if mps2:
                f.portion_size = _norm_space(mps2.group(1))

        # category: "... kategorisindedir" or "... kategorisinde yer alır"
        mc = re.search(r"\b([A-ZÇĞİÖŞÜa-zçğıöşü ]+?)\s+kategorisinde(?:\s+yer\s+alır)?\b", t)
        if mc:
            f.category = _norm_space(mc.group(1))

        # diet level: "Diyet uygunluğu: Düşük|Orta|Yüksek" or first token "Düşük."
        mdl = re.search(r"Diyet uygunluğu:\s*(Yüksek|Orta|Düşük)", t)
        if mdl:
            f.diet_level = mdl.group(1)
            f.diet_reason = _norm_space(t)
        else:
            mdl2 = re.match(r"^(Yüksek|Orta|Düşük)\.\s*(.*)$", t)
            if mdl2:
                f.diet_level = mdl2.group(1)
                f.diet_reason = mdl2.group(2).strip() or None

        # health tips / recommendations
        if "Şeker hastaları" in t or "doktorunuza danışın" in t:
            f.health_tips = _norm_space(t)
        if "tüketirken şunu unutma" in t.casefold():
            f.health_tips = _norm_space(t)

        facts[key] = f
    return facts


def merge_facts(primary: Dict[str, DessertFacts], secondary: Dict[str, DessertFacts]) -> Dict[str, DessertFacts]:
    # primary wins when it has a value
    merged: Dict[str, DessertFacts] = {}
    for key in set(primary.keys()) | set(secondary.keys()):
        a = primary.get(key)
        b = secondary.get(key)
        if a and not b:
            merged[key] = a
            continue
        if b and not a:
            merged[key] = b
            continue
        assert a and b
        merged[key] = DessertFacts(
            name=a.name or b.name,
            category=a.category or b.category,
            calories_per_100g=a.calories_per_100g or b.calories_per_100g,
            portion_size=a.portion_size or b.portion_size,
            portion_calories=a.portion_calories or b.portion_calories,
            diet_level=a.diet_level or b.diet_level,
            diet_reason=a.diet_reason or b.diet_reason,
            health_tips=a.health_tips or b.health_tips,
        )
    return merged


def paraphrase_inputs(rows: List[Dict[str, str]], rng: random.Random, per_row: int = 1) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for r in rows:
        tag = _extract_tag(r["input_text"])
        dessert = _extract_dessert_from_input(r["input_text"]) or ""
        if not tag:
            continue

        variants = generate_paraphrases(tag, dessert, rng, k=per_row)
        for v in variants:
            out.append({"input_text": v, "target_text": r["target_text"]})
    return out


def generate_paraphrases(tag: str, dessert: str, rng: random.Random, k: int) -> List[str]:
    tag = tag.strip()
    dessert = dessert.strip()

    # Keep the prefix tag the same to preserve task-conditioning.
    templates: List[str]
    if tag == "kalori":
        templates = [
            f"kalori: {dessert} kaç kaloridir?",
            f"kalori: {dessert} 1 porsiyon kaç kalori?",
            f"kalori: {dessert} 100 gram kaç kalori?",
            f"kalori: {dessert} kalori değeri nedir?",
            f"kalori: {dessert} günlük kaloriye etkisi ne olur?",
        ]
    elif tag == "diyet":
        templates = [
            f"diyet: {dessert} diyete uygun mu?",
            f"diyet: {dessert} diyet yaparken yenir mi?",
            f"diyet: {dessert} kilo aldırır mı?",
            f"diyet: {dessert} zayıflamaya engel olur mu?",
            f"diyet: {dessert} kalori bakımından nasıl bir tatlı?",
        ]
    elif tag == "kategori":
        templates = [
            f"kategori: {dessert} hangi tatlı kategorisine girer?",
            f"kategori: {dessert} hangi tür tatlıdır?",
            f"kategori: {dessert} hangi kategoriye ait?",
        ]
    elif tag == "bilgi":
        templates = [
            f"bilgi: {dessert} hakkında bilgi verir misin?",
            f"bilgi: {dessert} nedir?",
            f"bilgi: {dessert} nasıl bir tatlıdır?",
            f"bilgi: {dessert} hangi malzemelerden yapılır?",
        ]
    elif tag == "öneri":
        templates = [
            f"öneri: {dessert} için sağlıklı tüketim önerileri nelerdir?",
            f"öneri: {dessert} yerken neye dikkat etmeliyim?",
            f"öneri: {dessert} tüketirken nelere dikkat edeyim?",
            f"öneri: {dessert} yerine daha sağlıklı bir tatlı önerir misin?",
        ]
    elif tag == "sağlık":
        templates = [
            f"sağlık: {dessert} sağlıklı mıdır?",
            f"sağlık: {dessert} şeker hastası için uygun mu?",
            f"sağlık: {dessert} ne sıklıkla tüketilmeli?",
            f"sağlık: {dessert}'nın sağlığa faydaları var mı?",
        ]
    else:
        templates = [f"{tag}: {dessert} hakkında bilgi verir misin?"]

    templates = [_norm_space(t) for t in templates if dessert]
    if not templates:
        return []
    rng.shuffle(templates)
    return templates[: max(1, k)]


def _diet_rank(level: Optional[str]) -> Optional[int]:
    if not level:
        return None
    return {"Düşük": 0, "Orta": 1, "Yüksek": 2}.get(level)


def generate_comparisons(facts: Dict[str, DessertFacts], rng: random.Random, n: int) -> List[Dict[str, str]]:
    items = [f for f in facts.values() if f.name]
    by_key = { _normalize_key(f.name): f for f in items }
    keys = list(by_key.keys())
    if len(keys) < 2:
        return []

    out: List[Dict[str, str]] = []
    used: set[Tuple[str, str, str]] = set()

    topics = ["diyet", "kalori_portion", "kalori_100g"]
    # Cap attempts to avoid infinite loops when facts are missing.
    max_attempts = max(2000, n * 50)
    attempts = 0
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        akey, bkey = rng.sample(keys, 2)
        a = by_key[akey]
        b = by_key[bkey]
        topic = rng.choice(topics)
        tup = tuple(sorted([akey, bkey]) + [topic])
        if tup in used:
            continue
        used.add(tup)

        qa = make_comparison_qa(a, b, topic, rng)
        if qa:
            out.append(qa)
    return out


def make_comparison_qa(a: DessertFacts, b: DessertFacts, topic: str, rng: random.Random) -> Optional[Dict[str, str]]:
    if topic == "diyet":
        ar = _diet_rank(a.diet_level)
        br = _diet_rank(b.diet_level)
        if ar is None or br is None:
            return None
        better = a if ar > br else b if br > ar else None
        question_templates = [
            f"karşılaştırma: {a.name} mı yoksa {b.name} mı diyete daha uygundur?",
            f"karşılaştırma: Diyet için {a.name} mi {b.name} mi daha iyi seçim?",
            f"karşılaştırma: {a.name} ile {b.name} arasında hangisi diyete daha uygun?",
        ]
        inp = rng.choice(question_templates)
        if better is None:
            conclusion = "İkisi de diyet uygunluğu açısından benzer seviyededir."
        else:
            conclusion = f"Diyet açısından daha uygun olan seçenek: {better.name}."
        target = _norm_space(
            f"{a.name} diyet uygunluğu: {a.diet_level}. "
            f"{b.name} diyet uygunluğu: {b.diet_level}. "
            f"{conclusion}"
        )
        return {"input_text": inp, "target_text": target}

    if topic == "kalori_portion":
        if a.portion_calories is None or b.portion_calories is None:
            return None
        better = a if a.portion_calories < b.portion_calories else b if b.portion_calories < a.portion_calories else None
        inp = rng.choice(
            [
                f"karşılaştırma: {a.name} mı {b.name} mı daha az kalorili (porsiyon bazında)?",
                f"karşılaştırma: {a.name} ve {b.name} porsiyon kalorisi karşılaştırması yapar mısın?",
                f"karşılaştırma: Diyette {a.name} mi {b.name} mi daha mantıklı (porsiyon kalorisi)?",
            ]
        )
        if better is None:
            conclusion = "Porsiyon kalorileri birbirine eşittir."
        else:
            conclusion = f"Porsiyon bazında daha düşük kalorili olan: {better.name}."
        target = _norm_space(
            f"{a.name} porsiyon kalorisi: {a.portion_calories} kalori. "
            f"{b.name} porsiyon kalorisi: {b.portion_calories} kalori. "
            f"{conclusion}"
        )
        return {"input_text": inp, "target_text": target}

    if topic == "kalori_100g":
        if a.calories_per_100g is None or b.calories_per_100g is None:
            return None
        better = a if a.calories_per_100g < b.calories_per_100g else b if b.calories_per_100g < a.calories_per_100g else None
        inp = rng.choice(
            [
                f"karşılaştırma: 100 gramda {a.name} mı {b.name} mı daha az kalorili?",
                f"karşılaştırma: {a.name} ile {b.name} 100g kalori karşılaştırması yapar mısın?",
            ]
        )
        if better is None:
            conclusion = "100 gram kalori değerleri birbirine eşittir."
        else:
            conclusion = f"100 gram bazında daha düşük kalorili olan: {better.name}."
        target = _norm_space(
            f"{a.name} 100 gramda {a.calories_per_100g} kalori içerir. "
            f"{b.name} 100 gramda {b.calories_per_100g} kalori içerir. "
            f"{conclusion}"
        )
        return {"input_text": inp, "target_text": target}

    return None


def generate_synthetic_from_facts(facts: Dict[str, DessertFacts], rng: random.Random, n: int) -> List[Dict[str, str]]:
    items = [f for f in facts.values() if f.name]
    if not items:
        return []
    out: List[Dict[str, str]] = []
    used: set[Tuple[str, str]] = set()

    max_attempts = max(2000, n * 50)
    attempts = 0
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        f = rng.choice(items)
        kind = rng.choice(["kalori_combo", "diyet_plus_tip", "kategori_plus_kalori"])
        key = ( _normalize_key(f.name), kind)
        if key in used:
            continue
        used.add(key)
        qa = make_synthetic_qa(f, kind, rng)
        if qa:
            out.append(qa)
    return out


def make_synthetic_qa(f: DessertFacts, kind: str, rng: random.Random) -> Optional[Dict[str, str]]:
    if kind == "kalori_combo":
        if f.calories_per_100g is None and f.portion_calories is None:
            return None
        inp = rng.choice(
            [
                f"kalori: {f.name} hem 100 gramda hem porsiyonda kaç kalori?",
                f"kalori: {f.name} kalori bilgisi (100g ve porsiyon) nedir?",
            ]
        )
        parts = []
        if f.calories_per_100g is not None:
            parts.append(f"{f.name} 100 gramda {f.calories_per_100g} kalori içerir.")
        if f.portion_calories is not None:
            if f.portion_size:
                parts.append(f"Bir porsiyon ({f.portion_size}) yaklaşık {f.portion_calories} kaloridir.")
            else:
                parts.append(f"Bir porsiyon yaklaşık {f.portion_calories} kaloridir.")
        return {"input_text": inp, "target_text": _norm_space(" ".join(parts))}

    if kind == "diyet_plus_tip":
        if not f.diet_level and not f.diet_reason and not f.health_tips:
            return None
        inp = rng.choice(
            [
                f"diyet: {f.name} diyete uygun mu, daha sağlıklı tüketim için ne önerirsin?",
                f"öneri: {f.name} diyet yaparken tüketilecekse nasıl daha sağlıklı olur?",
            ]
        )
        parts = []
        if f.diet_level:
            parts.append(f"{f.name} için diyet uygunluğu: {f.diet_level}.")
        if f.diet_reason:
            parts.append(f.diet_reason.rstrip(".") + ".")
        if f.health_tips:
            parts.append("Öneri: " + f.health_tips.rstrip(".") + ".")
        return {"input_text": inp, "target_text": _norm_space(" ".join(parts))}

    if kind == "kategori_plus_kalori":
        if not f.category or (f.calories_per_100g is None and f.portion_calories is None):
            return None
        inp = rng.choice(
            [
                f"bilgi: {f.name} hangi kategoride ve kalori değeri nedir?",
                f"kategori: {f.name} kategorisi ve yaklaşık kalori bilgisi nedir?",
            ]
        )
        parts = [f"{f.name} kategorisi: {f.category}."]
        if f.calories_per_100g is not None:
            parts.append(f"100 gramda {f.calories_per_100g} kalori içerir.")
        if f.portion_calories is not None:
            parts.append(f"Porsiyon başına yaklaşık {f.portion_calories} kaloridir.")
        return {"input_text": inp, "target_text": _norm_space(" ".join(parts))}

    return None


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            w.writerow({"input_text": r["input_text"], "target_text": r["target_text"]})


def dedupe_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = set()
    out = []
    for r in rows:
        key = (_norm_space(r["input_text"]), _norm_space(r["target_text"]))
        if key in seen:
            continue
        seen.add(key)
        out.append({"input_text": key[0], "target_text": key[1]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Augment t5_tatli training CSV (input_text,target_text).")
    ap.add_argument("--input_csv", required=True, type=Path, help="Path to source CSV (input_text,target_text).")
    ap.add_argument("--tatli_json", default=Path("tatli_bilgiler.json"), type=Path, help="Path to tatli_bilgiler.json (optional).")
    ap.add_argument("--output_csv", required=True, type=Path, help="Path to write augmented CSV.")
    ap.add_argument("--target_rows", type=int, default=3000, help="Target total rows after augmentation.")
    ap.add_argument("--paraphrases_per_row", type=int, default=1, help="How many paraphrase inputs to generate per original row.")
    ap.add_argument("--comparison_rows", type=int, default=600, help="How many comparison QA rows to generate.")
    ap.add_argument("--synthetic_rows", type=int, default=900, help="How many synthetic QA rows to generate.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base_rows = read_csv_rows(args.input_csv)

    json_facts = read_json_facts(args.tatli_json)
    known_names = [f.name for f in json_facts.values() if f.name]
    csv_facts = build_facts_from_csv(base_rows, known_names=known_names if known_names else None)
    facts = merge_facts(csv_facts, json_facts)

    aug: List[Dict[str, str]] = []
    aug.extend(paraphrase_inputs(base_rows, rng=rng, per_row=max(0, args.paraphrases_per_row)))
    aug.extend(generate_comparisons(facts, rng=rng, n=max(0, args.comparison_rows)))
    aug.extend(generate_synthetic_from_facts(facts, rng=rng, n=max(0, args.synthetic_rows)))

    all_rows = dedupe_rows(base_rows + aug)

    # If still below target, top up with extra comparisons/synthetics (dedupe will cap repeats).
    safety = 0
    while len(all_rows) < args.target_rows and safety < 20:
        need = args.target_rows - len(all_rows)
        more = []
        more.extend(generate_comparisons(facts, rng=rng, n=max(0, min(need, 400))))
        more.extend(generate_synthetic_from_facts(facts, rng=rng, n=max(0, min(need, 600))))
        all_rows = dedupe_rows(all_rows + more)
        safety += 1

    write_csv(args.output_csv, all_rows[: args.target_rows])

    # Minimal console report
    print(f"Base rows: {len(base_rows)}")
    print(f"Augmented rows written: {min(len(all_rows), args.target_rows)} -> {args.output_csv}")
    print(f"Dessert facts merged: {len(facts)}")


if __name__ == "__main__":
    main()

