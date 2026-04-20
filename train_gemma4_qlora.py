"""
Gemma-4-E2B-it LoRA Fine-Tuning Scripti
Türkçe Matematik CoT Eğitimi için

Google Colab'de çalıştırılmalıdır.
GPU: T4 (16GB) veya daha iyisi önerilir.

Gerekli paketler:
!pip install -U transformers peft accelerate bitsandbytes trl datasets torch
"""

import os
import json
import random
import torch
from datasets import Dataset
try:
    from peft import LoraConfig, TaskType
except ImportError:
    LoraConfig = TaskType = None

try:
    from trl import SFTTrainer, SFTConfig
except ImportError:
    SFTTrainer = SFTConfig = None


# ============================================================
# 1. YAPILANDIRMA
# ============================================================

class Config:
    # Model
    MODEL_ID = "google/gemma-4-E2B-it"
    
    # Veri
    DATA_PATH = "/content/turkish_gsm8k.jsonl"
    MAX_SEQ_LENGTH = 1024
    
    # LoRA
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    LORA_TARGET_MODULES = ["linear"]
    
    # Eğitim
    EPOCHS = 3
    BATCH_SIZE = 4
    GRADIENT_ACCUMULATION = 4
    LEARNING_RATE = 2e-4
    LR_SCHEDULER_TYPE = "cosine"
    WARMUP_RATIO = 0.05
    FP16 = True
    BF16 = False
    
    # Çıktı
    OUTPUT_DIR = "./gemma4_turkish_math_lora"
    SAVE_STEPS = 200
    LOGGING_STEPS = 50
    EVAL_RATIO = 0.05
    
    # Thinking modu
    ENABLE_THINKING = True

    # Reproducibility
    SEED = 42


def require_training_dependencies():
    if None in (LoraConfig, TaskType, SFTTrainer, SFTConfig):
        raise ImportError("peft ve trl paketleri eğitim için kurulu olmalı.")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_records(records, eval_ratio, seed):
    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    eval_size = max(1, int(len(shuffled) * eval_ratio))
    eval_records = shuffled[:eval_size]
    train_records = shuffled[eval_size:]
    return train_records, eval_records


# ============================================================
# 2. VERİ YÜKLEME VE HAZIRLAMA
# ============================================================

def load_and_prepare_data(config):
    """JSONL dosyasını yükle, train/eval split yap, Dataset objelerine dönüştür."""
    
    records = []
    with open(config.DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    
    print(f"Toplam kayıt yüklendi: {len(records)}")
    
    # Train/eval split
    train_records, eval_records = split_records(records, config.EVAL_RATIO, config.SEED)
    
    print(f"Eğitim seti: {len(train_records)}")
    print(f"Değerlendirme seti: {len(eval_records)}")
    
    train_dataset = Dataset.from_list(train_records)
    eval_dataset = Dataset.from_list(eval_records)
    
    return train_dataset, eval_dataset


# ============================================================
# 3. EĞİTİM
# ============================================================

def train(config):
    """Ana eğitim fonksiyonu."""
    require_training_dependencies()
    set_seed(config.SEED)
    
    print("=" * 60)
    print("Gemma-4-E2B-it LoRA Fine-Tuning")
    print("Türkçe Matematik CoT Eğitimi")
    print("=" * 60)
    
    # Veriyi yükle
    train_dataset, eval_dataset = load_and_prepare_data(config)
    
    # LoRA yapılandırması
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    
    print(f"\nLoRA Yapılandırması:")
    print(f"  Rank (r): {config.LORA_R}")
    print(f"  Alpha: {config.LORA_ALPHA}")
    print(f"  Dropout: {config.LORA_DROPOUT}")
    print(f"  Hedef modüller: {config.LORA_TARGET_MODULES}")
    
    # SFTConfig oluştur
    sft_config = SFTConfig(
        output_dir="/tmp/gemma4_training_tmp",
        num_train_epochs=config.EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        warmup_ratio=config.WARMUP_RATIO,
        fp16=config.FP16,
        bf16=config.BF16,
        logging_steps=config.LOGGING_STEPS,
        save_strategy="no",
        eval_strategy="epoch",
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="tensorboard",
        max_grad_norm=1.0,
        weight_decay=0.01,
        max_length=config.MAX_SEQ_LENGTH,
    )
    
    # SFTTrainer oluştur
    trainer = SFTTrainer(
        model=config.MODEL_ID,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
        peft_config=lora_config,
    )
    
    # Eğitimi başlat
    print("\n" + "=" * 60)
    print("EĞİTİM BAŞLIYOR")
    print("=" * 60)
    
    trainer.train()
    
    # Son modeli kaydet
    print("\n" + "=" * 60)
    print("EĞİTİM TAMAMLANDI - MODEL DRIVE'A KAYDEDİLİYOR")
    print("=" * 60)
    
    # Geçici dosyaları temizle
    import shutil
    if os.path.exists(config.OUTPUT_DIR):
        shutil.rmtree(config.OUTPUT_DIR)
    
    # Modeli doğrudan Drive'a kaydet
    drive_path = "/content/drive/MyDrive/MathGPT/colab_outputs/gemma4_turkish_math_lora"
    os.makedirs(drive_path, exist_ok=True)
    
    trainer.save_model(drive_path)
    trainer.processing_class.save_pretrained(drive_path)
    
    # /tmp'deki geçici dosyaları sil
    if os.path.exists("/tmp/gemma4_training_tmp"):
        shutil.rmtree("/tmp/gemma4_training_tmp")
    
    print(f"\nModel Drive'a kaydedildi: {drive_path}/")
    print(f"Geçici dosyalar temizlendi.")
    
    return trainer


# ============================================================
# 4. ÇALIŞTIRMA
# ============================================================

if __name__ == "__main__":
    config = Config()
    trainer = train(config)
