# Colab Egitim Rehberi

Bu proje icin Google Colab'da egitim yaparken kullanilacak temel dosya:

- `output/turkish_gsm8k.jsonl`

Bu dosya Turkce GSM8K tabanli sozel matematik problemlerinden olusur.
Projede egitim icin tek veri seti budur.

## Kullanilacak Dosyalar

- Egitim verisi: `output/turkish_gsm8k.jsonl`
- Egitim scripti: `train_gemma4_qlora.py`
- Evaluation scripti: `eval_gemma4_math.py`
- Evaluation soru seti: `eval_questions.jsonl`

## Colab Akisi

Asagidaki hucrelerde yollar temsili. Drive yapina gore sonra duzelt.

### Hucre 1: Drive bagla

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Hucre 2: Yol ayarlari

```python
# Colab'da gorunen Drive yolu
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/MathGPT"
DRIVE_DATASET_PATH = f"{DRIVE_PROJECT_DIR}/output/turkish_gsm8k.jsonl"
DRIVE_SCRIPT_PATH = f"{DRIVE_PROJECT_DIR}/train_gemma4_qlora.py"
DRIVE_EVAL_SCRIPT_PATH = f"{DRIVE_PROJECT_DIR}/eval_gemma4_math.py"
DRIVE_EVAL_QUESTIONS_PATH = f"{DRIVE_PROJECT_DIR}/eval_questions.jsonl"

LOCAL_DATASET_PATH = "/content/turkish_gsm8k.jsonl"
LOCAL_SCRIPT_PATH = "/content/train_gemma4_qlora.py"
LOCAL_EVAL_SCRIPT_PATH = "/content/eval_gemma4_math.py"
LOCAL_EVAL_QUESTIONS_PATH = "/content/eval_questions.jsonl"
LOCAL_OUTPUT_DIR = "/content/gemma4_turkish_math_lora"
```

### Hucre 3: Dosyalari local ortama kopyala

```python
!cp "$DRIVE_DATASET_PATH" "$LOCAL_DATASET_PATH"
!cp "$DRIVE_SCRIPT_PATH" "$LOCAL_SCRIPT_PATH"
!cp "$DRIVE_EVAL_SCRIPT_PATH" "$LOCAL_EVAL_SCRIPT_PATH"
!cp "$DRIVE_EVAL_QUESTIONS_PATH" "$LOCAL_EVAL_QUESTIONS_PATH"

!ls -lh "$LOCAL_DATASET_PATH"
!ls -lh "$LOCAL_SCRIPT_PATH"
!ls -lh "$LOCAL_EVAL_SCRIPT_PATH"
!ls -lh "$LOCAL_EVAL_QUESTIONS_PATH"
```

### Hucre 4: Paketleri kur

```python
!pip install -U "torch>=2.4.0" tensorboard
!pip install -U "transformers>=4.57.0"
!pip install -U \
  "datasets==3.3.2" \
  "accelerate==1.4.0" \
  "bitsandbytes==0.45.3" \
  "trl==0.21.0" \
  "peft==0.14.0" \
  sentencepiece
```

A100 kullaniyorsan kaynak koddan derlemek yerine hazir wheel kullan. Colab ortamin `Python 3.12 + torch 2.10 + CUDA 12.8` ise asagidaki wheel uygundur.

```python
!pip install "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
```

Eger bu wheel ortamla uyusmazsa `flash-attn` kurmadan devam edebilirsin. Bu scriptte egitim yolu 4-bit QLoRA degil, Gemma 4 ile daha guvenli olan normal LoRA yukleme yoludur.

### Hucre 5: Hugging Face login

```python
from huggingface_hub import login

HF_TOKEN = "hf_YOUR_TOKEN_HERE"
login(HF_TOKEN)
```

### Hucre 6: Egitimi baslat

```python
import importlib.util

spec = importlib.util.spec_from_file_location(
    "train_gemma4_qlora",
    "/content/train_gemma4_qlora.py",
)
train_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_module)

config = train_module.Config()

config.MODEL_ID = "google/gemma-4-E2B-it"
config.DATA_PATH = "/content/turkish_gsm8k.jsonl"
config.OUTPUT_DIR = "/content/gemma4_turkish_math_lora"

# Temel ayarlar
config.MAX_SEQ_LENGTH = 1024
config.EPOCHS = 3
config.BATCH_SIZE = 4
config.GRADIENT_ACCUMULATION = 4
config.LEARNING_RATE = 2e-4
config.FP16 = True
config.BF16 = False
config.ENABLE_THINKING = True
config.SEED = 42

trainer = train_module.train(config)
```

Not:
- Bu script Gemma 4 icin `4-bit QLoRA` kullanmaz.
- Bunun nedeni, bazi `peft + gemma4` kombinasyonlarinda `Gemma4ClippableLinear` hatasi alinabilmesidir.
- Mevcut akista model normal yuklenir, sonra LoRA uygulanir.

### Hucre 7: Ciktilari Drive'a kaydet

```python
DRIVE_OUTPUT_DIR = f"{DRIVE_PROJECT_DIR}/colab_outputs/gemma4_turkish_math_lora"

!mkdir -p "$DRIVE_OUTPUT_DIR"
!cp -r /content/gemma4_turkish_math_lora/* "$DRIVE_OUTPUT_DIR"

!ls -lah "$DRIVE_OUTPUT_DIR"
```

### Hucre 8: Evaluation calistir

Bu hucre egitim sonrasi adapter'i yukleyip kucuk test seti uzerinde accuracy raporu verir.

```python
!python3 /content/eval_gemma4_math.py \
  --base-model-id google/gemma-4-E2B-it \
  --adapter-path /content/gemma4_turkish_math_lora/final_adapter \
  --eval-dataset /content/eval_questions.jsonl
```

### Hucre 9: Evaluation sonucunu Drive'a yaz

```python
DRIVE_EVAL_OUTPUT = f"{DRIVE_PROJECT_DIR}/colab_outputs/eval_output.txt"

!python3 /content/eval_gemma4_math.py \
  --base-model-id google/gemma-4-E2B-it \
  --adapter-path /content/gemma4_turkish_math_lora/final_adapter \
  --eval-dataset /content/eval_questions.jsonl > "$DRIVE_EVAL_OUTPUT"

!ls -lh "$DRIVE_EVAL_OUTPUT"
```

## Notlar

- Bu akista sadece `turkish_gsm8k.jsonl` kullanilir.
- `Gemma 4 E2B IT` modeli kullanilir: `google/gemma-4-E2B-it`
- Egitim sonrasi kalite kontrolu icin `eval_gemma4_math.py` ve `eval_questions.jsonl` kullanilir.

## Donanim Onerisi

### T4 icin daha guvenli ayarlar

```python
config.MAX_SEQ_LENGTH = 512
config.BATCH_SIZE = 1
config.GRADIENT_ACCUMULATION = 8
config.FP16 = True
config.BF16 = False
```

### A100 icin uygun ayarlar

```python
config.MAX_SEQ_LENGTH = 1024
config.BATCH_SIZE = 4
config.GRADIENT_ACCUMULATION = 4
```

## Kontrol Hucreleri

Veri dosyasinin varligini kontrol etmek icin:

```python
!ls -lh "$DRIVE_DATASET_PATH"
!ls -lh "$DRIVE_EVAL_SCRIPT_PATH"
!ls -lh "$DRIVE_EVAL_QUESTIONS_PATH"
```

Local tarafta dosyayi kontrol etmek icin:

```python
!ls -lh /content/turkish_gsm8k.jsonl
```
