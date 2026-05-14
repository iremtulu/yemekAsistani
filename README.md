# Tatlı Asistanı (TatliAsistani)

Türk mutfağı odaklı bir **Expo (React Native)** mobil uygulaması ve **FastAPI** ile yazılmış backend API’sinden oluşur. Tatlı görüntü sınıflandırma, tarif arama, sohbet asistanı (RAG + MT5), kişiye özel diyet planı ve günlük beslenme takibi gibi özellikleri bir araya getirir.

## Özellikler

- **Asistan:** Backend `/chat` uç noktası üzerinden beslenme ve mutfak sorularına yanıt; RAG (ChromaDB) ve yerel MT5 modeli ile zenginleştirilmiş cevaplar.
- **Takip:** Kalori / günlük kayıt akışı (uygulama içi depolama ve API ile uyumlu).
- **Diyet:** Kişisel parametrelere göre 7 günlük öğün planı (Gemini API ile üretilir).
- **Profil:** Kullanıcı tercihleri ve profil verileri.
- **Görüntü ile tatlı tanıma:** Backend’de eğitilmiş MobileNet tabanlı Keras modeli (`.h5` / `.keras`); mobil tarafta TFLite desteği için `assets/tatli_modeli.tflite`.
- **Tarifler:** İnternetten çekilen ve önbelleğe alınan Türk yemekleri tarifleri; `/tarif`, `/tarif/ara`, `/dishes` uç noktaları.

## Teknolojiler

| Katman | Teknoloji |
|--------|-----------|
| Mobil | Expo 54, Expo Router, React 19, TypeScript |
| Backend | FastAPI, Uvicorn |
| ML / LLM | TensorFlow/Keras, Transformers, MT5 (yerel), Sentence Transformers, ChromaDB |
| Üretken AI | Google Gemini (`google-genai`, diyet planı ve isteğe bağlı akışlar) |

## Gereksinimler

- **Node.js** 20+ (LTS önerilir) ve npm  
- **Python** 3.10+  
- **Git**  
- Fiziksel cihazda test için bilgisayarınızın **yerel ağ IP’si** (Android/iOS emülatör veya telefon `/predict` ve diğer API’lere erişir)

## Kurulum — mobil uygulama

```bash
npm install
```

Geliştirme sunucusu:

```bash
npm start
```

Ardından Expo Go veya geliştirme build ile projeyi açın (`npm run android` / `npm run ios`).

### API adresi

Mobil uygulama backend’e `constants/api.ts` içindeki `API_BASE_URL` ile bağlanır. **Kendi makinenizin LAN IP’sini** yazın; örnek:

```ts
const LOCAL_IP = '192.168.1.50'; // kendi IP'niz
```

Android cihaz veya emülatör için `localhost` çoğu zaman çalışmaz; gerçek IP kullanın.

## Kurulum — backend

```bash
cd Backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
```

### Ortam değişkenleri

`Backend` klasöründe `.env` oluşturun:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Anahtar yoksa backend açılır; Gemini ile üretilen özellikler (ör. kişisel diyet planı) sınırlı veya devre dışı kalabilir. Detaylar için `Backend/main.py` içindeki yükleme mesajlarına bakın.

### Çalıştırma

`Backend` dizininde model dosyalarının bulunduğundan emin olun (`final_tatli_uzmani_v1.h5` veya `.keras` gibi — projede bu isimler kullanılıyor). Sonra:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Swagger arayüzü: `http://localhost:8000/docs`

### MT5 sohbet modeli (opsiyonel)

Repo boyutunu sınırlamak için **`Backend/mt5_model/`** klasörü `.gitignore` ile dışarıda bırakılmış olabilir. Sohbet asistanının tam MT5 yükünü kullanması için:

- `Backend/mt5_model/` altına eğitilmiş model dosyalarını (ör. `config.json`, `tokenizer.json`, `model.safetensors`, vb.) kendi ortamınızda yerleştirin, **veya**
- `scripts/` altındaki eğitim script’leri ve `KAGGLE_MT5_EGITIM_REHBERI.md` ile modeli yeniden üretin.

`ChatBot` yapılandırması için `Backend/chatbot.py` dosyasına bakın.

## Önemli dosyalar

- `app/(tabs)/` — sekme ekranları: Asistan, Takip, Diyet, Profil  
- `Backend/main.py` — tüm REST uç noktaları  
- `Backend/recipe_scraper.py` — tarif çekme ve önbellek  
- `Backend/chatbot.py` — sohbet ve RAG mantığı  
- `turk_yemekleri.json`, `tarifler.json`, `tatli_bilgiler.json` — yemek ve içerik verileri

## Lisans ve katkı

Bu depo kişisel / eğitim amaçlı kullanım için oluşturulmuştur. Katkı veya lisans için depo sahibi ile iletişime geçin.

---

**Not:** Üretilen diyet ve beslenme önerileri tıbbi teşhis veya tedavi yerine geçmez; sağlık kararları için uzman görüşü alın.
