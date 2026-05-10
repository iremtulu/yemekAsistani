## Kaggle'da mT5-base Eğitim Rehberi (Türk Mutfağı Chatbot)

### Ön Bilgi
- **Model:** `google/mt5-base` (580M parametre)
- **Veri:** `turk_mutfagi_egitim_10k.csv` (10.000 satır, 150 Türk yemeği)
- **GPU:** Kaggle T4 (16GB VRAM), batch_size=2, gradient_accumulation=8

---

## 1) Dataset Yükleme

- Kaggle → **Datasets** → **New Dataset**
- Şu dosyaları yükle:
  - `turk_mutfagi_egitim_10k.csv`
  - `train_mt5_small_kaggle.py` (mT5-base ayarlı eğitim scripti)
  - `turk_yemekleri.json` (opsiyonel, referans için)
- Dataset adı: **`tatli_asistani`** (private olabilir)

## 2) Notebook Oluştur

- Kaggle → **Notebooks** → **New Notebook**
- **Settings → Accelerator: GPU T4 x2** (veya T4 x1)
- "Add data" → yüklediğin `tatli_asistani` dataseti ekle

## 3) Kurulum (Notebook Hücresi 1)

Kaggle notebook'unda bash komutu çalıştırmak için satır başına `!` koyulur:

```python
!pip -q install -U "transformers>=4.40" "datasets>=2.18" "accelerate>=0.28" "sentencepiece>=0.1.99"
```

## 4) Eğitim (Notebook Hücresi 2)

> **ÖNEMLİ:** Aşağıdaki komutu olduğu gibi kopyalayıp Kaggle notebook hücresine yapıştırın.
> Aşağıdaki komut Kaggle'daki gerçek dosya yoluna göre ayarlanmıştır.

```python
!python /kaggle/input/datasets/sezgingrbz/tatli-asistani/train_mt5_small_kaggle.py \
  --train_csv "/kaggle/input/datasets/sezgingrbz/tatli-asistani/turk_mutfagi_egitim_10k.csv" \
  --model_name "google/mt5-base" \
  --output_dir "/kaggle/working/mt5_turk_mutfagi_out" \
  --num_train_epochs 5 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --max_source_len 128 \
  --max_target_len 256 \
  --test_size 0.05 \
  --predict_with_generate
```

### Dataset adını Kaggle'da nasıl bulursun?
Notebook'a dataset ekledikten sonra şu hücreyi çalıştırarak doğru yolu görebilirsin:

```python
import os
for d in os.listdir("/kaggle/input"):
    print(d)
    for f in os.listdir(f"/kaggle/input/{d}"):
        print(f"  {f}")
```

### Tahmini Eğitim Süresi
- T4 GPU'da (effective batch = 2x8 = 16): ~2-3 saat (5 epoch)
- P100 GPU'da: ~1.5-2 saat

## 5) Çıktılar

- **Model klasörü:** `/kaggle/working/mt5_turk_mutfagi_out/final`
- Kaggle'da sağ panelden **Output** olarak kaydet
- İçinde: `config.json`, `model.safetensors`, `tokenizer.json`, `spiece.model` vb.

## 6) Modeli İndirme

Kaggle output'tan ZIP olarak indir, veya Hugging Face'e yükle:

```python
!pip -q install huggingface_hub

from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="/kaggle/working/mt5_turk_mutfagi_out/final",
    repo_id="KULLANICI_ADIN/turk-mutfagi-mt5-base",
    repo_type="model"
)
```

---

## Pratik Öneriler

| Konu | Öneri |
|------|-------|
| **VRAM yetersiz** | `--per_device_train_batch_size 1 --gradient_accumulation_steps 16` dene |
| **fp16 hatası** | Kaggle ortamı otomatik algılanır; sorun olursa scripte `fp16=False` yap |
| **Aşırı uzun cevap** | `--max_target_len 256` genelde yeterli |
| **Etiket dengesi** | CSV'de karsilastirma %51, kalori %8, diyet %6, besin %6 |
| **Overfitting** | Eval loss artmaya başlarsa epoch sayısını azalt (3-4) |

## Veri Seti Üretimi (Yerel Bilgisayarda)

Eğitim CSV'sini yeniden üretmek için (bu adım opsiyoneldir, CSV zaten hazır):

```bash
python generate_training_data.py \
  --json ../turk_yemekleri.json \
  --output turk_mutfagi_egitim_10k.csv \
  --target_rows 10000 \
  --seed 42
```

Bu script `turk_yemekleri.json`'daki 150 yemekten otomatik olarak:
- Per-dish QA (kalori, diyet, bilgi, oneri, saglik, kategori, besin, alerjen, bolge)
- Karsilastirma QA (diyet, kalori, protein, lif)
- Dogal dil sorulari (etiketsiz)

uretir.
