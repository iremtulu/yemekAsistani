"""
Türk tarif sitelerinden anlık tarif çeken scraper modülü.

Birincil kaynak: yemek.com (iyi yapılandırılmış veri)
Yedek kaynak: nefisyemektarifleri.com (geniş veritabanı)
Yerel cache: Aynı tarifi tekrar çekmemek için JSON tabanlı cache.
"""

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup, Tag

CACHE_PATH = Path(__file__).parent / "recipe_cache.json"
REQUEST_TIMEOUT = 12
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "tr-TR,tr;q=0.9"}


# ---------------------------------------------------------------------------
# Veri modeli
# ---------------------------------------------------------------------------
@dataclass
class Recipe:
    dish_id: str
    title: str
    source_url: str
    prep_time: str = ""
    cook_time: str = ""
    servings: str = ""
    calories: str = ""
    difficulty: str = ""
    ingredients: List[str] = field(default_factory=list)
    steps: List[str] = field(default_factory=list)
    tips: str = ""
    fetched_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Türkçe → URL slug dönüşümü
# ---------------------------------------------------------------------------
_TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _slugify(text: str) -> str:
    s = text.lower().translate(_TR_MAP)
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    s = re.sub(r"[\s_]+", "-", s.strip())
    return re.sub(r"-+", "-", s).strip("-")


def _normalize_ws(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)  # strip residual HTML tags
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# HTTP yardımcıları
# ---------------------------------------------------------------------------
def _get(url: str) -> Optional[BeautifulSoup]:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            return BeautifulSoup(resp.text, "html.parser")
    except requests.RequestException:
        pass
    return None


def _extract_json_ld(soup: BeautifulSoup) -> Optional[dict]:
    """Schema.org Recipe JSON-LD varsa döndür."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("@type") == "Recipe":
                        return item
            elif isinstance(data, dict):
                if data.get("@type") == "Recipe":
                    return data
                if "@graph" in data:
                    for item in data["@graph"]:
                        if isinstance(item, dict) and item.get("@type") == "Recipe":
                            return item
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _parse_iso_duration(iso: str) -> str:
    """PT30M → '30 dakika', PT1H15M → '1 saat 15 dakika', PT1.5H → '1 saat 30 dakika'"""
    if not iso:
        return ""
    m = re.match(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?", iso)
    if not m:
        return iso
    hours_s, mins_s = m.group(1), m.group(2)
    total_mins = 0
    if hours_s:
        total_mins += float(hours_s) * 60
    if mins_s:
        total_mins += float(mins_s)
    total_mins = int(round(total_mins))
    if total_mins == 0:
        return iso
    h, m_rem = divmod(total_mins, 60)
    parts = []
    if h:
        parts.append(f"{h} saat")
    if m_rem:
        parts.append(f"{m_rem} dakika")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# yemek.com scraper
# ---------------------------------------------------------------------------
def _flatten(seq) -> list:
    """Nested list/str yapılarını düz listeye çevirir."""
    out = []
    if isinstance(seq, str):
        out.append(seq)
    elif isinstance(seq, dict):
        text = seq.get("text", "")
        if text:
            out.append(text)
        for item in seq.get("itemListElement", []):
            out.extend(_flatten(item))
    elif isinstance(seq, list):
        for item in seq:
            out.extend(_flatten(item))
    return out


def _parse_yemekcom_jsonld(data: dict, url: str, dish_id: str) -> Recipe:
    ingredients = [_normalize_ws(s) for s in _flatten(data.get("recipeIngredient", [])) if s.strip()]

    raw_steps = _flatten(data.get("recipeInstructions", []))
    steps = [_normalize_ws(s) for s in raw_steps if s.strip()]

    servings_raw = data.get("recipeYield", "")
    if isinstance(servings_raw, list):
        servings_raw = servings_raw[0] if servings_raw else ""

    calories = ""
    nutrition = data.get("nutrition", {})
    if isinstance(nutrition, dict):
        calories = nutrition.get("calories", "")

    return Recipe(
        dish_id=dish_id,
        title=_normalize_ws(data.get("name", "")),
        source_url=url,
        prep_time=_parse_iso_duration(data.get("prepTime", "")),
        cook_time=_parse_iso_duration(data.get("cookTime", "")),
        servings=str(servings_raw),
        calories=str(calories),
        ingredients=ingredients,
        steps=steps,
        fetched_at=time.time(),
    )


def _parse_yemekcom_html(soup: BeautifulSoup, url: str, dish_id: str) -> Recipe:
    title = ""
    h1 = soup.find("h1")
    if h1:
        title = _normalize_ws(h1.get_text())

    ingredients: List[str] = []
    ing_section = soup.find("div", class_="ingredient-group") or soup.find(
        "ul", class_=re.compile(r"ingredient", re.I)
    )
    if ing_section:
        for li in ing_section.find_all("li"):
            txt = _normalize_ws(li.get_text())
            if txt:
                ingredients.append(txt)
    if not ingredients:
        for li in soup.select("li[class*='ingredient']"):
            txt = _normalize_ws(li.get_text())
            if txt:
                ingredients.append(txt)

    steps: List[str] = []
    directions = soup.find("ol", class_=re.compile(r"direction|instruction|step", re.I))
    if directions:
        for li in directions.find_all("li"):
            txt = _normalize_ws(li.get_text())
            if txt:
                steps.append(txt)
    if not steps:
        for el in soup.select("[class*='direction'] li, [class*='step'] li"):
            txt = _normalize_ws(el.get_text())
            if txt:
                steps.append(txt)

    prep_time = cook_time = servings = ""
    for span in soup.find_all(["span", "div", "p"], string=re.compile(r"dakika|saat|kişilik", re.I)):
        txt = _normalize_ws(span.get_text())
        if "hazırlama" in txt.lower():
            prep_time = txt
        elif "pişirme" in txt.lower():
            cook_time = txt
        elif "kişilik" in txt.lower():
            servings = txt

    return Recipe(
        dish_id=dish_id,
        title=title,
        source_url=url,
        prep_time=prep_time,
        cook_time=cook_time,
        servings=servings,
        ingredients=ingredients,
        steps=steps,
        fetched_at=time.time(),
    )


def scrape_yemekcom(dish_name: str, dish_id: str) -> Optional[Recipe]:
    slug = _slugify(dish_name)

    direct_url = f"https://yemek.com/tarif/{slug}/"
    soup = _get(direct_url)
    if soup:
        ld = _extract_json_ld(soup)
        if ld:
            return _parse_yemekcom_jsonld(ld, direct_url, dish_id)
        return _parse_yemekcom_html(soup, direct_url, dish_id)

    search_url = f"https://yemek.com/?s={quote_plus(dish_name)}"
    soup = _get(search_url)
    if not soup:
        return None

    first_link = soup.select_one("a[href*='/tarif/']")
    if not first_link or not isinstance(first_link, Tag):
        return None
    href = first_link.get("href", "")
    if isinstance(href, list):
        href = href[0]
    if not href:
        return None

    if not href.startswith("http"):
        href = f"https://yemek.com{href}"

    recipe_soup = _get(href)
    if not recipe_soup:
        return None

    ld = _extract_json_ld(recipe_soup)
    if ld:
        return _parse_yemekcom_jsonld(ld, href, dish_id)
    return _parse_yemekcom_html(recipe_soup, href, dish_id)


# ---------------------------------------------------------------------------
# nefisyemektarifleri.com scraper (yedek)
# ---------------------------------------------------------------------------
def scrape_nefis(dish_name: str, dish_id: str) -> Optional[Recipe]:
    search_url = f"https://www.nefisyemektarifleri.com/?s={quote_plus(dish_name)}"
    soup = _get(search_url)
    if not soup:
        return None

    first_link = soup.select_one("article a[href*='nefisyemektarifleri.com']") or soup.select_one(
        "h2 a[href*='nefisyemektarifleri.com']"
    )
    if not first_link or not isinstance(first_link, Tag):
        links = soup.find_all("a", href=re.compile(r"nefisyemektarifleri\.com/[^?#]+/$"))
        recipe_links = [
            a
            for a in links
            if a.get("href")
            and "/kategori/" not in str(a.get("href"))
            and "/blog/" not in str(a.get("href"))
            and "/liste/" not in str(a.get("href"))
        ]
        first_link = recipe_links[0] if recipe_links else None

    if not first_link or not isinstance(first_link, Tag):
        return None

    href = first_link.get("href", "")
    if isinstance(href, list):
        href = href[0]
    if not href:
        return None

    recipe_soup = _get(str(href))
    if not recipe_soup:
        return None

    ld = _extract_json_ld(recipe_soup)
    if ld:
        return _parse_yemekcom_jsonld(ld, str(href), dish_id)

    title = ""
    h1 = recipe_soup.find("h1")
    if h1:
        title = _normalize_ws(h1.get_text())

    ingredients: List[str] = []
    ing_header = recipe_soup.find(string=re.compile(r"[Mm]alzemeler"))
    if ing_header:
        parent = ing_header.find_parent(["div", "section", "article"])
        if parent:
            for li in parent.find_all("li"):
                txt = _normalize_ws(li.get_text())
                if txt:
                    ingredients.append(txt)

    if not ingredients:
        for li in recipe_soup.select("ul.recipe-content li, ul[class*='ingredient'] li"):
            txt = _normalize_ws(li.get_text())
            if txt:
                ingredients.append(txt)

    steps: List[str] = []
    directions_div = recipe_soup.find("div", class_=re.compile(r"yapilis|content-text|entry-content"))
    if directions_div:
        for p in directions_div.find_all("p"):
            txt = _normalize_ws(p.get_text())
            if txt and len(txt) > 15 and "malzeme" not in txt.lower():
                steps.append(txt)

    return Recipe(
        dish_id=dish_id,
        title=title,
        source_url=str(href),
        ingredients=ingredients,
        steps=steps,
        fetched_at=time.time(),
    )


# ---------------------------------------------------------------------------
# Cache katmanı
# ---------------------------------------------------------------------------
class RecipeCache:
    def __init__(self, path: Path = CACHE_PATH, ttl_hours: float = 168):
        self._path = path
        self._ttl = ttl_hours * 3600
        self._data: dict = {}
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self, dish_id: str) -> Optional[Recipe]:
        entry = self._data.get(dish_id)
        if not entry:
            return None
        if time.time() - entry.get("fetched_at", 0) > self._ttl:
            return None
        try:
            return Recipe(**{k: v for k, v in entry.items() if k != "fetched_at"}, fetched_at=entry.get("fetched_at", 0))
        except TypeError:
            return None

    def put(self, recipe: Recipe):
        self._data[recipe.dish_id] = recipe.to_dict()
        self._save()

    def has_fresh(self, dish_id: str) -> bool:
        return self.get(dish_id) is not None


# ---------------------------------------------------------------------------
# Ana API – backend'den çağrılacak fonksiyon
# ---------------------------------------------------------------------------
_cache = RecipeCache()


def get_recipe(dish_name: str, dish_id: Optional[str] = None) -> Optional[Recipe]:
    """
    Tarif getir: önce cache → yemek.com → nefisyemektarifleri.com
    dish_id verilmezse dish_name'den otomatik üretilir.
    """
    if not dish_id:
        dish_id = _slugify(dish_name).replace("-", "_")

    cached = _cache.get(dish_id)
    if cached:
        return cached

    recipe = scrape_yemekcom(dish_name, dish_id)
    if recipe and recipe.ingredients:
        _cache.put(recipe)
        return recipe

    recipe = scrape_nefis(dish_name, dish_id)
    if recipe and recipe.ingredients:
        _cache.put(recipe)
        return recipe

    return None


def search_recipe(query: str) -> Optional[Recipe]:
    """
    Serbest metin araması: Kullanıcının "karnıyarık nasıl yapılır" gibi
    sorgularını doğrudan tarif sitesinde arar.
    """
    dish_id = _slugify(query).replace("-", "_")
    return get_recipe(query, dish_id)


def get_recipe_as_text(dish_name: str, dish_id: Optional[str] = None) -> str:
    """Tarifi chatbot cevabı olarak kullanılabilecek düz metin formatında döndür."""
    recipe = get_recipe(dish_name, dish_id)
    if not recipe:
        return f"'{dish_name}' tarifi şu an bulunamadı."

    parts = [f"## {recipe.title}\n"]

    meta = []
    if recipe.servings:
        meta.append(f"Kişi sayısı: {recipe.servings}")
    if recipe.prep_time:
        meta.append(f"Hazırlık: {recipe.prep_time}")
    if recipe.cook_time:
        meta.append(f"Pişirme: {recipe.cook_time}")
    if recipe.calories:
        meta.append(f"Kalori: {recipe.calories}")
    if meta:
        parts.append(" | ".join(meta))
        parts.append("")

    if recipe.ingredients:
        parts.append("**Malzemeler:**")
        for ing in recipe.ingredients:
            parts.append(f"  • {ing}")
        parts.append("")

    if recipe.steps:
        parts.append("**Yapılışı:**")
        for i, step in enumerate(recipe.steps, 1):
            parts.append(f"  {i}. {step}")
        parts.append("")

    if recipe.tips:
        parts.append(f"**Püf noktası:** {recipe.tips}")

    parts.append(f"\nKaynak: {recipe.source_url}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "mercimek çorbası"
    print(f"Aranıyor: {query}\n")
    print(get_recipe_as_text(query))
