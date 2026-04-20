# 🧮 MathGPT - Gemma 4 Türkçe Matematik CoT Asistanı

Google **Gemma-4-E2B-it** üzerine fine-tune edilmiş, Türkçe matematik sorularını adım adım çözümleyen (Chain-of-Thought) açık kaynak modeli.

🔗 **Model:** [HF Hub - ozayyyy23/gemma4-turkish-math-cot](https://huggingface.co/ozayyyy23/gemma4-turkish-math-cot)

## 🚀 Hızlı Başlangıç

### 1. Kurulum (1 dakika)

```bash
git clone -b v3 https://github.com/ozayys/MathGPT.git
cd MathGPT
pip install -r requirements.txt
```

### 2. Streamlit Arayüzünü Çalıştır

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılacak. Soruyu yaz, **"Cevap Al"** butonuna bas.

### 3. Python API ile Kullan

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "google/gemma-4-E2B-it",
    trust_remote_code=True,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("ozayyyy23/gemma4-turkish-math-cot")
model = PeftModel.from_pretrained(base, "ozayyyy23/gemma4-turkish-math-cot")

messages = [
    {"role": "user", "content": "Bir çiftlikte 9 koyun ve 7 tavuk var. Toplam ayak sayısı kaçtır?"}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=4096)
print(tokenizer.decode(outputs[0]))
```

## 📊 Performans

| Metrik | Değer |
|--------|-------|
| Eval Doğruluğu | **%95** (19/20) |
| Eğitim Verisi | 8.792 Türkçe GSM8K sorusu |
| Fine-tune Türü | LoRA (r=16, alpha=32) |
| Max Token | 4096 |

## 📁 Proje Yapısı

```
MathGPT/
├── app.py                    # Streamlit GUI
├── train_gemma4_qlora.py     # Colab eğitim scripti
├── eval_gemma4_math.py       # Değerlendirme
├── convert_to_jsonl.py       # Veri önişleme
├── eval_questions.jsonl      # Test soruları
├── requirements.txt          # Bağımlılıklar
└── tests/                    # Unit testleri
```

## 🛠️ Eğitim

Colab'da çalıştır:

```bash
!python train_gemma4_qlora.py
```

Detaylı Colab adımları için `train_gemma4_qlora.py` içindeki yorumları oku.

## 📄 Lisans

Apache-2.0
