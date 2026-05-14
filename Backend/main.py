import asyncio
from typing import Optional
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import io
import json
import re
import numpy as np
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from google import genai

from recipe_scraper import get_recipe, search_recipe, get_recipe_as_text
from chatbot import ChatBot
from demo_config import DEMO_MODE

gemini_client = None
_gemini_api_key = os.getenv("GEMINI_API_KEY", "")
if _gemini_api_key and _gemini_api_key != "YOUR_API_KEY_HERE":
    try:
        gemini_client = genai.Client(api_key=_gemini_api_key)
        print("[OK] Gemini API hazir.")
    except Exception as e:
        print(f"[!] Gemini baglanti hatasi: {e}")
else:
    print("[!] GEMINI_API_KEY ayarlanmamis. Backend/.env dosyasini kontrol edin.")

# Not: "gemini-3.1-flash" API'de yok (404). Flash: gemini-3-flash-preview; 3.1 hafif: gemini-3.1-flash-lite(-preview).
_GEMINI_COMPARE_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_COMPARE_MODELS",
        "gemini-3-flash-preview,gemini-3.1-flash-lite,gemini-3.1-flash-lite-preview,"
        "gemini-2.5-flash-lite,gemini-2.5-flash",
    ).split(",")
    if m.strip()
]


def _gemini_compare_reply(user_message: str, rag_structured: str) -> tuple[Optional[str], str, str]:
    """
    RAG ozet satiri + kullanici sorusu ile Gemini yaniti uretir.
    Donus: (metin veya None, kullanilan_model veya '', hata_metni; basarida hata '').
    """
    if not gemini_client:
        return None, "", "GEMINI_API_KEY ayarlanmamis veya istemci olusturulamadi."

    ctx = rag_structured.strip() if rag_structured else ""
    prompt = (
        "Sen Turk mutfagi ve saglikli beslenme konusunda yardimci bir asistansin.\n"
        "Asagidaki VERI satiri vektorel arama (RAG) ile secilen tek yemegin ozet besin bilgisidir. "
        "VERI bos veya '(yok)' ise yine de soruyu Turkce cevapla; bu durumda kesin rakam uydurma, "
        "genel ve ihtiyatli oneriler ver.\n\n"
        f"VERI:\n{ctx if ctx else '(yok)'}\n\n"
        f"KULLANICI SORUSU:\n{user_message.strip()}\n\n"
        "Turkce, madde imi veya kisa paragraflarla, net ve maksimum 12 cumle ile yanitla."
    )

    last_err = ""
    for model_name in _GEMINI_COMPARE_MODELS:
        try:
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = (response.text or "").strip()
            if not text:
                last_err = f"{model_name}: bos yanit"
                continue
            return text, model_name, ""
        except Exception as e:
            last_err = f"{model_name}: {e}"
            err_s = str(e).lower()
            if "429" in err_s or "resource_exhausted" in err_s:
                continue
            # Bilinmeyen / kapali model: siradakini dene
            if (
                "404" in err_s
                or "not found" in err_s
                or "not_found" in err_s
                or "invalid model" in err_s
                or "unsupported" in err_s
            ):
                continue
            return None, "", last_err
    return None, "", last_err or "Uygun Gemini modeli bulunamadi."

app = FastAPI(title="Türk Mutfağı Asistanı API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Görsel Tanıma Modeli (MobileNetV2) ──────────────────────────────────────
MODEL_NAME = "final_tatli_uzmani_v1.h5"
model = None

custom_objects = {"preprocess_input": preprocess_input}

try:
    if os.path.exists(MODEL_NAME):
        model = tf.keras.models.load_model(
            MODEL_NAME,
            custom_objects=custom_objects,
            compile=False,
        )
        print("[OK] Model basariyla yuklendi!")
    else:
        print(f"[!] {MODEL_NAME} dosyasi bulunamadi.")
except Exception as e:
    print(f"[!] Model yukleme hatasi: {e}")

CLASS_NAMES = [
    "asure", "ayva_tatlisi", "baklava", "gullac", "haytali",
    "kabak tatlisi", "kalburabasti", "katmer", "kazandibi", "kerebic",
    "kirecte kabak tatlisi", "kombe", "kunefe", "lokma", "musebbek",
    "nevzine tatlisi", "peynir helvasi", "revani", "sambali", "sekerpare",
    "soguk baklava", "tas kadayif", "tavuk gogsu", "tulumba", "un helvası",
]


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model yüklü değil!"}

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))

        img_array = np.array(image).astype("float32")
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        idx = np.argmax(predictions[0])

        return {
            "dessert": CLASS_NAMES[idx],
            "confidence": float(predictions[0][idx]),
            "status": "success",
        }
    except Exception as e:
        print(f"[!] Tahmin hatasi: {e}")
        return {"error": str(e)}


# ── Tarif Endpoint'leri ──────────────────────────────────────────────────────
@app.get("/tarif")
async def tarif_getir(
    dish_name: str = Query(..., description="Yemek adı, ör: mercimek çorbası"),
    dish_id: str = Query(None, description="Opsiyonel dish_id"),
):
    """Bir Türk yemeğinin tarifini anlık olarak internet'ten çeker (cache'li)."""
    recipe = get_recipe(dish_name, dish_id)
    if not recipe:
        return {"error": f"'{dish_name}' tarifi bulunamadı.", "status": "not_found"}
    return {"recipe": recipe.to_dict(), "status": "success"}


@app.get("/tarif/ara")
async def tarif_ara(
    q: str = Query(..., description="Arama sorgusu, ör: kolay çorba tarifleri"),
):
    """Serbest metin ile tarif arar."""
    recipe = search_recipe(q)
    if not recipe:
        return {"error": f"'{q}' için tarif bulunamadı.", "status": "not_found"}
    return {"recipe": recipe.to_dict(), "status": "success"}


@app.get("/tarif/metin")
async def tarif_metin(
    dish_name: str = Query(..., description="Yemek adı"),
    dish_id: str = Query(None, description="Opsiyonel dish_id"),
):
    """Tarifi chatbot dostu düz metin olarak döndürür."""
    text = get_recipe_as_text(dish_name, dish_id)
    return {"text": text, "status": "success"}


# ── Chatbot ──────────────────────────────────────────────────────────────────
print("Chatbot yukleniyor...")
chatbot = ChatBot(use_mt5=True)
print("[OK] Chatbot hazir!")


class ChatRequest(BaseModel):
    message: str
    compare_with_gemini: bool = True


class ChatResponse(BaseModel):
    reply: str
    intent: str
    dishes_found: list[str]
    source: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    rag_docs: int = 0
    status: str = "success"
    gemini_reply: Optional[str] = None
    gemini_model_used: Optional[str] = None
    gemini_error: Optional[str] = None


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Sağlıklı beslenme chatbot'u. Kullanıcının sorusuna cevap verir."""
    pq = chatbot.router.parse(req.message)
    result = chatbot.chat(req.message)

    gemini_reply: Optional[str] = None
    gemini_model_used: Optional[str] = None
    gemini_error: Optional[str] = None

    if req.compare_with_gemini:
        if not gemini_client:
            gemini_error = "GEMINI_API_KEY ayarlanmamis veya istemci olusturulamadi."
        else:
            rag_ctx, _ = chatbot.get_rag_structured_line(req.message)
            gr, gm, gerr = await asyncio.to_thread(_gemini_compare_reply, req.message, rag_ctx)
            if gr:
                gemini_reply = gr
                gemini_model_used = gm or None
            else:
                gemini_error = gerr or "Gemini yanit uretemedi."

    return ChatResponse(
        reply=result["reply"],
        intent=pq.intent,
        dishes_found=[d.display_name for d in pq.dishes],
        source=result["source"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        rag_docs=result["rag_docs"],
        gemini_reply=gemini_reply,
        gemini_model_used=gemini_model_used,
        gemini_error=gemini_error,
    )


# ── Yemek Veritabani ──────────────────────────────────────────────────────────
DISHES_JSON = Path(__file__).parent.parent / "turk_yemekleri.json"
_dishes_cache: list[dict] = []

def _load_dishes() -> list[dict]:
    global _dishes_cache
    if not _dishes_cache:
        _dishes_cache = json.loads(DISHES_JSON.read_text(encoding="utf-8"))
    return _dishes_cache


@app.get("/dishes")
def list_dishes(
    category: Optional[str] = Query(None, description="Kategori filtresi, orn: Corba"),
    q: Optional[str] = Query(None, description="Arama metni"),
):
    """Tum yemekleri listeler. Opsiyonel kategori veya metin filtresi."""
    dishes = _load_dishes()
    if category:
        cat_lower = category.lower()
        dishes = [d for d in dishes if cat_lower in d.get("category", "").lower()]
    if q:
        q_lower = q.lower()
        dishes = [d for d in dishes if q_lower in d.get("display_name", "").lower()
                  or q_lower in d.get("id", "").lower()]
    return {"dishes": dishes, "count": len(dishes)}


@app.get("/dishes/{dish_id}")
def get_dish(dish_id: str):
    """Tek bir yemegin detaylarini dondurur."""
    all_dishes = _load_dishes()
    for d in all_dishes:
        if d["id"] == dish_id:
            return {"dish": d, "status": "success"}
    return {"error": f"'{dish_id}' bulunamadi.", "status": "not_found"}


@app.get("/dishes/categories/list")
def list_categories():
    """Mevcut kategorileri listeler."""
    dishes = _load_dishes()
    cats = sorted(set(d.get("category", "") for d in dishes))
    return {"categories": cats}


class DietPlanRequest(BaseModel):
    age: int = 25
    gender: str = "male"
    height_cm: int = 170
    weight_kg: int = 70
    goal: str = "maintain"
    allergens: list[str] = []
    disliked_foods: str = ""
    health_conditions: list[str] = []
    activity_level: str = "moderate"


DIET_PROMPT_TEMPLATE = """Sen uzman bir Turk diyetisyensin. Asagidaki kisi bilgilerine gore 7 gunluk, gunluk 6 ogunluk bir diyet listesi hazirlayacaksin.

KISI BILGILERI:
- Yas: {age}
- Cinsiyet: {gender}
- Boy: {height_cm} cm
- Kilo: {weight_kg} kg
- Hedef: {goal}
- Alerjenler: {allergens}
- Sevmedigi/yiyemedigi yemekler: {disliked_foods}
- Saglik durumlari: {health_conditions}
- Aktivite seviyesi: {activity_level}

OGUN YAPISI (her gun icin 6 ogun):
- kahvalti: Kahvalti
- ara_ogun_1: Kusluk Ara Ogun
- ogle: Ogle Yemegi
- ara_ogun_2: Ikindi Ara Ogun
- aksam: Aksam Yemegi
- gece: Gece Atistirmasi

KURALLAR:
1. Kahvaltida hafif ve saglikli secimler yap (yumurta, peynir, sebze, tam tahil ekmek gibi)
2. Ana ogunlerde (ogle, aksam) dengeli protein/karbonhidrat/yag iceren yemekler sec
3. Ara ogunlerde meyve, kuruyemis, yogurt, kuru meyve gibi hafif atistirmaliklar sec
4. Gece atistirmasinda cok hafif secimler yap (bitki cayi, sut, birkaç badem gibi)
5. Alerjenleri icerebilecek yemekleri KESINLIKLE dahil etme
6. Sevmedigi/yiyemedigi yemekleri KESINLIKLE dahil etme
7. Saglik durumuna uygun sec:
   - Diyabet: Dusuk sekerli, dusuk glisemik indeksli yemekler
   - Yuksek tansiyon: Dusuk tuzlu yemekler
   - Kolesterol: Dusuk yagli, lif agirlikli yemekler
   - Mide rahatsizligi: Asidik ve baharatli yemeklerden kacin
8. HER OGUNDE yiyecekleri AYRI AYRI listele. Her yiyecegin adi, grami ve kalorisini yaz.
9. Her gun icin kisa bir "note" yaz (10-15 kelime). O gunun beslenme stratejisini ozetle.
   Ornekler: "Protein agirlikli toparlanma gunu", "Lif zengini hafif detoks gunu", "Kompleks karbonhidrat odakli enerji gunu"
10. Mumkun oldugunca Turk mutfagindan yemekler sec
11. Haftanin her gunu farkli yemekler olsun, cesitlilik sagla
12. Kisinin hedefine gore toplam kaloriyi ayarla:
    - Kilo vermek: Gunluk ihtiyactan 300-500 kcal dusuk
    - Korumak: Gunluk ihtiyac kadar
    - Kilo almak: Gunluk ihtiyactan 300-500 kcal yuksek
    - Kas yapmak: Yuksek proteinli, gunluk ihtiyactan 200-400 kcal yuksek

CIKTI FORMATI:
Sadece JSON formatinda yanit ver, baska hicbir sey yazma.
Her ogun icinde "items" dizisi olacak. Her item ayri bir yiyecek.

{{"plan": [
  {{
    "day": 1,
    "note": "Protein agirlikli dengeli baslangic gunu",
    "meals": {{
      "kahvalti": {{
        "items": [
          {{"name": "Menemen (2 yumurta, domates, biber)", "grams": 200, "calories": 220}},
          {{"name": "Tam bugday ekmegi", "grams": 50, "calories": 120}},
          {{"name": "Beyaz peynir", "grams": 40, "calories": 100}}
        ]
      }},
      "ara_ogun_1": {{
        "items": [
          {{"name": "Elma", "grams": 150, "calories": 78}},
          {{"name": "Cig badem", "grams": 15, "calories": 90}}
        ]
      }},
      "ogle": {{
        "items": [
          {{"name": "Izgara tavuk gogus", "grams": 150, "calories": 250}},
          {{"name": "Bulgur pilavi", "grams": 100, "calories": 150}},
          {{"name": "Mevsim salatasi (zeytinyagli)", "grams": 150, "calories": 80}}
        ]
      }},
      "ara_ogun_2": {{
        "items": [
          {{"name": "Yogurt", "grams": 150, "calories": 90}}
        ]
      }},
      "aksam": {{
        "items": [
          {{"name": "Mercimek corbasi", "grams": 250, "calories": 180}},
          {{"name": "Tam bugday ekmegi", "grams": 40, "calories": 96}}
        ]
      }},
      "gece": {{
        "items": [
          {{"name": "Papatya cayi", "grams": 200, "calories": 5}}
        ]
      }}
    }},
    "total_calories": 1559
  }}
]}}

ONEMLI: Her "items" icinde en az 1 yiyecek olmali. Her yiyecegin "name", "grams" ve "calories" alanlari ZORUNLU. Her gunun "note" alani ZORUNLU. 7 gunun hepsini yaz. Sadece JSON, baska aciklama yok."""


GOAL_LABELS = {
    "lose": "Kilo vermek",
    "maintain": "Kiloyu korumak",
    "gain": "Kilo almak",
    "muscle": "Kas yapmak",
}
GENDER_LABELS = {"male": "Erkek", "female": "Kadin"}
ACTIVITY_LABELS = {
    "sedentary": "Hareketsiz (masa basi is)",
    "light": "Hafif aktif (haftada 1-3 gun egzersiz)",
    "moderate": "Orta aktif (haftada 3-5 gun egzersiz)",
    "active": "Aktif (haftada 6-7 gun egzersiz)",
    "very_active": "Cok aktif (gunluk yogun spor)",
}


def _parse_gemini_json(text: str) -> dict:
    """Gemini yanitindan JSON cikart."""
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)
    cleaned = cleaned.strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        if start != -1:
            cleaned = cleaned[start:]
    if not cleaned.endswith("}"):
        end = cleaned.rfind("}")
        if end != -1:
            cleaned = cleaned[:end + 1]
    return json.loads(cleaned)


@app.post("/diet-plan")
async def generate_diet_plan(req: DietPlanRequest):
    """Gemini AI ile kisisellestirilmis 7 gunluk 6 ogunluk diyet plani olusturur."""
    if not gemini_client:
        return {"error": "Gemini API yapilandirilmamis. GEMINI_API_KEY gerekli.", "status": "error"}

    allergen_text = ", ".join(req.allergens) if req.allergens else "Yok"
    health_text = ", ".join(req.health_conditions) if req.health_conditions else "Yok"
    disliked_text = req.disliked_foods.strip() if req.disliked_foods.strip() else "Yok"

    prompt = DIET_PROMPT_TEMPLATE.format(
        age=req.age,
        gender=GENDER_LABELS.get(req.gender, req.gender),
        height_cm=req.height_cm,
        weight_kg=req.weight_kg,
        goal=GOAL_LABELS.get(req.goal, req.goal),
        allergens=allergen_text,
        disliked_foods=disliked_text,
        health_conditions=health_text,
        activity_level=ACTIVITY_LABELS.get(req.activity_level, req.activity_level),
    )

    MODELS_TO_TRY = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash",
    ]

    last_error = None
    for model_name in MODELS_TO_TRY:
        try:
            print(f"[*] Denenen model: {model_name}")
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            result = _parse_gemini_json(response.text)

            if "plan" not in result:
                return {"error": "AI yaniti beklenmeyen formatta.", "status": "error"}

            for day in result["plan"]:
                day.setdefault("note", "")
                for meal_key, meal_data in day.get("meals", {}).items():
                    items = meal_data.get("items", [])
                    for it in items:
                        it.setdefault("grams", 0)
                        it.setdefault("calories", 0)
                    meal_data["total_calories"] = sum(it.get("calories", 0) for it in items)
                day["total_calories"] = sum(
                    m.get("total_calories", 0) for m in day.get("meals", {}).values()
                )

            print(f"[OK] Diyet plani '{model_name}' ile olusturuldu.")
            return {"plan": result["plan"], "status": "success"}

        except json.JSONDecodeError as e:
            print(f"[!] Gemini JSON parse hatasi ({model_name}): {e}")
            return {"error": "AI yanitini isleyemedik. Lutfen tekrar deneyin.", "status": "error"}
        except Exception as e:
            last_error = e
            print(f"[!] {model_name} hatasi: {e}")
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                continue
            return {"error": f"AI servisi hatasi: {str(e)}", "status": "error"}

    return {"error": f"Tum modeller kota limitine ulasti. Lutfen daha sonra tekrar deneyin. ({last_error})", "status": "error"}


class EstimateCaloriesRequest(BaseModel):
    food_name: str
    grams: float


CALORIE_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]

_besin_cache: list[dict] | None = None

def _load_besin_tablosu() -> list[dict]:
    global _besin_cache
    if _besin_cache is not None:
        return _besin_cache
    p = Path(__file__).parent / "besin_tablosu.json"
    if p.exists():
        _besin_cache = json.loads(p.read_text(encoding="utf-8"))
    else:
        _besin_cache = []
    return _besin_cache


def _normalize(text: str) -> str:
    """Turkce karakterleri ASCII'ye cevirip kucuk harfe donusturur."""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜâîûê", "cgiosuCGIOSUaiue")
    return text.lower().translate(tr_map).strip()


def _find_in_besin_tablosu(query: str) -> int | None:
    """besin_tablosu.json icinde fuzzy arama yapar, calories_per_100g dondurur."""
    besinler = _load_besin_tablosu()
    q = _normalize(query)

    for item in besinler:
        if _normalize(item["name"]) == q:
            return item["calories_per_100g"]
        for alias in item.get("aliases", []):
            if _normalize(alias) == q:
                return item["calories_per_100g"]

    for item in besinler:
        n = _normalize(item["name"])
        if n in q or q in n:
            return item["calories_per_100g"]
        for alias in item.get("aliases", []):
            a = _normalize(alias)
            if a in q or q in a:
                return item["calories_per_100g"]

    from difflib import get_close_matches
    all_names = {}
    for item in besinler:
        all_names[_normalize(item["name"])] = item["calories_per_100g"]
        for alias in item.get("aliases", []):
            all_names[_normalize(alias)] = item["calories_per_100g"]

    matches = get_close_matches(q, all_names.keys(), n=1, cutoff=0.6)
    if matches:
        return all_names[matches[0]]

    return None


def _find_in_dishes(query: str) -> int | None:
    """turk_yemekleri.json icinde arama yapar, calories_per_100g dondurur."""
    dishes = _load_dishes()
    q = _normalize(query)
    for d in dishes:
        if _normalize(d.get("display_name", "")) == q:
            return d.get("calories_per_100g")
    for d in dishes:
        dn = _normalize(d.get("display_name", ""))
        if dn in q or q in dn:
            return d.get("calories_per_100g")
    return None


@app.post("/estimate-calories")
async def estimate_calories(req: EstimateCaloriesRequest):
    """Yemek adi ve gram miktarindan kalori tahmini yapar. Oncelik: besin_tablosu -> turk_yemekleri -> Gemini."""

    cal_100 = _find_in_besin_tablosu(req.food_name)
    if cal_100 is not None:
        estimated = round(cal_100 * req.grams / 100)
        return {"food_name": req.food_name, "grams": req.grams, "calories": estimated, "source": "local", "status": "success"}

    cal_100 = _find_in_dishes(req.food_name)
    if cal_100 is not None:
        estimated = round(cal_100 * req.grams / 100)
        return {"food_name": req.food_name, "grams": req.grams, "calories": estimated, "source": "dishes", "status": "success"}

    if not gemini_client:
        return {"food_name": req.food_name, "grams": req.grams, "calories": 0, "source": "none", "status": "error",
                "error": "Besin veritabaninda bulunamadi ve Gemini yapilandirilmamis."}

    prompt = (
        f'"{req.food_name}" yiyeceginin {req.grams} grami kac kaloridir? '
        f'Sadece JSON yanit ver: {{"calories": sayi}}'
    )

    for model_name in CALORIE_MODELS:
        try:
            response = gemini_client.models.generate_content(model=model_name, contents=prompt)
            data = _parse_gemini_json(response.text)
            cal = int(data.get("calories", 0))
            return {"food_name": req.food_name, "grams": req.grams, "calories": cal, "source": "ai", "status": "success"}
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                continue
            return {"error": str(e), "status": "error"}

    return {"food_name": req.food_name, "grams": req.grams, "calories": 0, "source": "unknown", "status": "error"}


@app.get("/")
def home():
    return {
        "status": "Online",
        "demo_mode": DEMO_MODE,
        "model_ready": model is not None,
        "chatbot_ready": chatbot is not None,
        "rag_ready": chatbot.rag is not None if chatbot else False,
        "endpoints": [
            "/predict", "/chat", "/tarif", "/tarif/ara", "/tarif/metin",
            "/dishes", "/dishes/{dish_id}", "/dishes/categories/list",
            "/diet-plan", "/estimate-calories",
        ],
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("BACKEND_HOST", "0.0.0.0")
    port = int(os.getenv("BACKEND_PORT", "8000"))
    reload = os.getenv("BACKEND_RELOAD", "1").strip().lower() in {"1", "true", "yes", "on"}
    uvicorn.run("main:app", host=host, port=port, reload=reload)
