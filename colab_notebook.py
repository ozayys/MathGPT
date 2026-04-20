# ============================================================
# GEMMA-4-E2B-it | TÜRKÇE MATEMATİK CoT FINE-TUNING
# A100 GPU için optimize edilmiş profesyonel eğitim pipeline'ı
# Google Colab / Kaggle / herhangi bir A100 ortamında çalışır
# ============================================================

# ============================================================
# HÜCRE 1: GEREKLİ PAKETLERİ KUR
# ============================================================
# !pip install -U transformers peft accelerate bitsandbytes trl datasets torch tensorboard wandb flash-attn --no-build-isolation

import os
import json
import random
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from pathlib import Path
from importlib.util import find_spec

try:
    import wandb
except ImportError:  # pragma: no cover - runtime dependency guard
    wandb = None
from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    BitsAndBytesConfig,
    GenerationConfig,
)
try:
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        TaskType,
        PeftModel,
        LoftQConfig,
    )
except ImportError:  # pragma: no cover - runtime dependency guard
    LoraConfig = get_peft_model = prepare_model_for_kbit_training = TaskType = PeftModel = LoftQConfig = None

try:
    from trl import SFTConfig, SFTTrainer
except ImportError:  # pragma: no cover - runtime dependency guard
    SFTConfig = SFTTrainer = None

# ============================================================
# HÜCRE 2: SABİTLER VE REPRODUCIBILITY
# ============================================================

SEED = 42

def set_seed(seed: int = 42):
    """Tüm random kaynakları sabitle."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)


def require_training_dependencies():
    if None in (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        TaskType,
        PeftModel,
        SFTTrainer,
    ):
        raise ImportError("wandb/peft/trl bağımlılıkları eksik; Colab eğitim ortamında kurulmalı.")


def resolve_attention_implementation(flash_attn_available: bool) -> str:
    return "flash_attention_2" if flash_attn_available else "eager"


def parse_model_response(response: str, show_thinking: bool = True) -> str:
    if show_thinking:
        return response.strip()
    if "<|channel>thought" in response and "<|channel|>" in response:
        return response.split("<|channel|>", 1)[1].strip()
    return response.strip()

# ============================================================
# HÜCRE 3: YAPILANDIRMA
# ============================================================

@dataclass
class TrainingConfig:
    """
    A100 GPU için optimize edilmiş eğitim yapılandırması.
    A100 40GB/80GB VRAM'e göre ayarlanmıştır.
    """
    
    # --- Model ---
    MODEL_ID: str = "google/gemma-4-E2B-it"
    
    # --- Veri ---
    DATA_PATH: str = "/content/turkish_gsm8k.jsonl"
    MAX_SEQ_LENGTH: int = 2048          # A100'de uzun context mümkün
    USE_PACKING: bool = False           # SFTTrainer packing (dikkatli kullan)
    
    # --- LoRA ---
    LORA_R: int = 64                    # A100'de yüksek rank mümkün
    LORA_ALPHA: int = 128               # alpha = 2 * r
    LORA_DROPOUT: float = 0.05
    LORA_TARGET_MODULES: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        # "embed_tokens"  # Embedding eğitimi büyük vocab ile (262k) belleği çok tüketir
    ])
    LORA_BIAS: str = "none"
    USE_LOFTQ: bool = False             # LoftQ quantization (isteğe bağlı)
    
    # --- Eğitim ---
    NUM_EPOCHS: int = 5                 # 15K veri için 5 epoch ideal
    BATCH_SIZE: int = 16                # A100 40GB için
    GRADIENT_ACCUMULATION: int = 2      # Effective batch = 32
    LEARNING_RATE: float = 1e-4         # LoRA için konservatif LR
    LR_SCHEDULER_TYPE: str = "cosine"
    WARMUP_RATIO: float = 0.03
    WEIGHT_DECAY: float = 0.01
    MAX_GRAD_NORM: float = 1.0
    CLIP_GRADS: bool = True
    
    # --- Precision ---
    USE_BF16: bool = True               # A100 BF16 native destekler
    USE_FP16: bool = False
    USE_8BIT: bool = False              # A100'de BF16 yeterli, 8-bit gerekmez
    
    # --- Strateji ---
    GRADIENT_CHECKPOINTING: bool = True
    GRADIENT_CHECKPOINTING_KWARGS: Dict = field(default_factory=lambda: {"use_reentrant": False})
    OPTIM: str = "adamw_torch"          # A100'de paged_adamw gerekmez
    
    # --- Eval ---
    EVAL_RATIO: float = 0.05
    EVAL_STRATEGY: str = "steps"
    EVAL_STEPS: int = 200
    
    # --- Kaydetme ---
    OUTPUT_DIR: str = "./gemma4_turkish_math_lora"
    SAVE_STRATEGY: str = "steps"
    SAVE_STEPS: int = 200
    SAVE_TOTAL_LIMIT: int = 5
    SAVE_ONLY_ADAPTER: bool = True
    
    # --- Logging ---
    LOGGING_STEPS: int = 25
    LOG_LEVEL: str = "info"
    REPORT_TO: str = "wandb"            # "tensorboard" veya "wandb"
    WANDB_PROJECT: str = "gemma4-turkish-math"
    WANDB_RUN_NAME: str = "gemma4-E2B-math-cot-lora64"
    
    # --- Thinking ---
    ENABLE_THINKING: bool = True
    THINKING_TOKEN: str = "<|think|>"
    
    # --- Generation (test için) ---
    GEN_MAX_NEW_TOKENS: int = 1024
    GEN_TEMPERATURE: float = 0.7
    GEN_TOP_P: float = 0.95
    GEN_TOP_K: int = 50
    GEN_REPETITION_PENALTY: float = 1.1

# ============================================================
# HÜCRE 4: WANDB BAŞLATMA (opsiyonel)
# ============================================================

def init_wandb(config: TrainingConfig):
    """Weights & Biases ile loglama başlat."""
    if config.REPORT_TO == "wandb" and wandb is not None:
        try:
            wandb.init(
                project=config.WANDB_PROJECT,
                name=config.WANDB_RUN_NAME,
                config={
                    "model_id": config.MODEL_ID,
                    "lora_r": config.LORA_R,
                    "lora_alpha": config.LORA_ALPHA,
                    "lora_dropout": config.LORA_DROPOUT,
                    "target_modules": config.LORA_TARGET_MODULES,
                    "max_seq_length": config.MAX_SEQ_LENGTH,
                    "num_epochs": config.NUM_EPOCHS,
                    "batch_size": config.BATCH_SIZE,
                    "gradient_accumulation": config.GRADIENT_ACCUMULATION,
                    "learning_rate": config.LEARNING_RATE,
                    "warmup_ratio": config.WARMUP_RATIO,
                    "weight_decay": config.WEIGHT_DECAY,
                    "bf16": config.USE_BF16,
                    "gradient_checkpointing": config.GRADIENT_CHECKPOINTING,
                    "thinking_enabled": config.ENABLE_THINKING,
                }
            )
            print("✅ W&B başlatıldı")
        except Exception as e:
            print(f"⚠️ W&B başlatılamadı, tensorboard kullanılacak: {e}")
            config.REPORT_TO = "tensorboard"
    elif config.REPORT_TO == "wandb":
        print("⚠️ wandb kurulu değil, tensorboard kullanılacak")
        config.REPORT_TO = "tensorboard"

# ============================================================
# HÜCRE 5: VERİ YÜKLEME VE İŞLEME
# ============================================================

def load_and_prepare_data(config: TrainingConfig):
    """
    JSONL dosyasını yükle, kalite kontrolü yap,
    train/eval split yap, Dataset objelerine dönüştür.
    """
    print("=" * 60)
    print("VERİ YÜKLENİYOR")
    print("=" * 60)
    
    if not os.path.exists(config.DATA_PATH):
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {config.DATA_PATH}")
    
    records = []
    skipped = 0
    
    with open(config.DATA_PATH, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                
                # Format doğrulama
                if "messages" not in record:
                    skipped += 1
                    continue
                if len(record["messages"]) != 2:
                    skipped += 1
                    continue
                
                user_content = record["messages"][0].get("content", "")
                assistant_content = record["messages"][1].get("content", "")
                
                if not user_content or not assistant_content:
                    skipped += 1
                    continue
                
                # Uzunluk kontrolü - çok uzun örnekleri filtrele
                if len(user_content) + len(assistant_content) > config.MAX_SEQ_LENGTH * 3:
                    skipped += 1
                    continue
                
                records.append(record)
                
            except (json.JSONDecodeError, KeyError, IndexError):
                skipped += 1
                continue
    
    print(f"  Toplam okunan: {len(records) + skipped}")
    print(f"  Geçerli kayıt: {len(records)}")
    print(f"  Atlanan: {skipped}")
    
    # Shuffle
    random.shuffle(records)
    
    # Train/eval split
    eval_size = max(1, int(len(records) * config.EVAL_RATIO))
    eval_records = records[:eval_size]
    train_records = records[eval_size:]
    
    train_dataset = Dataset.from_list(train_records)
    eval_dataset = Dataset.from_list(eval_records)
    
    print(f"\n  Eğitim seti: {len(train_dataset):,}")
    print(f"  Eval seti:   {len(eval_dataset):,}")
    
    return train_dataset, eval_dataset

# ============================================================
# HÜCRE 6: MODEL VE TOKENIZER YÜKLEME
# ============================================================

def load_model_and_tokenizer(config: TrainingConfig):
    """
    A100 için optimize edilmiş model yükleme.
    
    A100 BF16 native desteklediği için:
    - 4-bit quantization ZORUNLU DEĞİL (ama bellek tasarrufu için opsiyonel)
    - BF16 precision kullan (daha stabil training)
    - Flash Attention 2 destekli
    """
    print("\n" + "=" * 60)
    print("MODEL YÜKLENİYOR")
    print("=" * 60)
    require_training_dependencies()
    attn_impl = resolve_attention_implementation(find_spec("flash_attn") is not None)
    
    # Tokenizer
    print("  Tokenizer yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_ID,
        trust_remote_code=True,
        padding_side="right",
        use_fast=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    
    # Model yükleme stratejisi
    if config.USE_8BIT:
        # 8-bit quantization (daha az VRAM, biraz daha düşük kalite)
        print("  8-bit quantization ile yükleniyor...")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if config.USE_BF16 else torch.float16,
            attn_implementation=attn_impl,
        )
    else:
        # Full precision BF16 (A100 için önerilen)
        print("  BF16 full precision ile yükleniyor...")
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if config.USE_BF16 else torch.float16,
            attn_implementation=attn_impl,
        )
    
    # Gradient checkpointing (quantization olmadan da kullanılabilir)
    if config.GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=config.GRADIENT_CHECKPOINTING_KWARGS
        )
    
    # Bellek bilgisi
    gpu_mem = torch.cuda.memory_allocated() / 1e9
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_properties(0).name
    
    print(f"\n  ✅ Model yüklendi: {config.MODEL_ID}")
    print(f"  GPU: {gpu_name}")
    print(f"  Toplam VRAM: {gpu_total:.1f} GB")
    print(f"  Kullanılan VRAM: {gpu_mem:.1f} GB")
    print(f"  Boş VRAM: {gpu_total - gpu_mem:.1f} GB")
    print(f"  Precision: {'BF16' if config.USE_BF16 else 'FP16'}")
    print(f"  Attention: {attn_impl}")
    
    return model, tokenizer

# ============================================================
# HÜCRE 7: LoRA YAPILANDIRMASI
# ============================================================

def setup_lora(config: TrainingConfig, model):
    """
    A100 için optimize edilmiş LoRA yapılandırması.
    
    Yüksek rank (r=64) + geniş target modules = daha iyi adaptasyon.
    Embedding layer dahil = Türkçe token temsilleri öğrenilir.
    """
    print("\n" + "=" * 60)
    print("LoRA YAPILANDIRMASI")
    print("=" * 60)
    
    if config.USE_LOFTQ:
        # LoftQ: LoRA + Quantization-aware training
        loftq_config = LoftQConfig(loftq_bits=4)
        lora_config = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=config.LORA_TARGET_MODULES,
            task_type=TaskType.CAUSAL_LM,
            bias=config.LORA_BIAS,
            init_lora_weights="loftq",
            loftq_config=loftq_config,
        )
    else:
        # Standart LoRA (gaussian init)
        lora_config = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=config.LORA_TARGET_MODULES,
            task_type=TaskType.CAUSAL_LM,
            bias=config.LORA_BIAS,
            init_lora_weights="gaussian",
            use_rslora=False,
        )
    
    model = get_peft_model(model, lora_config)
    
    # Parametre analizi
    trainable_params = 0
    all_params = 0
    module_trainable = {}
    
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            # Modül bazlı takip
            module_name = name.split('.')[0] if '.' in name else name
            if module_name not in module_trainable:
                module_trainable[module_name] = 0
            module_trainable[module_name] += param.numel()
    
    print(f"  LoRA Rank (r): {config.LORA_R}")
    print(f"  LoRA Alpha: {config.LORA_ALPHA}")
    print(f"  LoRA Dropout: {config.LORA_DROPOUT}")
    print(f"  Target Modules: {config.LORA_TARGET_MODULES}")
    print(f"  Init: {'LoftQ' if config.USE_LOFTQ else 'Gaussian'}")
    print(f"\n  Eğitilebilir parametreler: {trainable_params:,}")
    print(f"  Toplam parametreler: {all_params:,}")
    print(f"  Eğitilen oran: {100 * trainable_params / all_params:.2f}%")
    print(f"\n  Modül bazlı dağılım:")
    for mod, count in sorted(module_trainable.items(), key=lambda x: -x[1]):
        print(f"    {mod}: {count:,} ({100 * count / trainable_params:.1f}%)")
    
    return model

# ============================================================
# HÜCRE 8: PROMPT FORMATLAMA
# ============================================================

def create_formatting_func(config: TrainingConfig, tokenizer):
    """
    Gemma 4 chat template ile prompt formatlama fonksiyonu oluştur.
    Thinking token'ı sistem prompt'una eklenir.
    """
    def format_prompt(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=config.ENABLE_THINKING,
        )
        
        return {"text": text}
    
    return format_prompt

# ============================================================
# HÜCRE 9: CALLBACK'LER
# ============================================================

class EvalLoggingCallback(TrainerCallback):
    """Eval loss'u W&B'ye logla."""
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            print(f"\n  📊 Eval Loss (step {state.global_step}): {metrics['eval_loss']:.4f}")

class MemoryCallback(TrainerCallback):
    """GPU bellek kullanımını logla."""
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 100 == 0:
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"  📈 GPU Memory (step {state.global_step}): {mem:.1f} GB")

# ============================================================
# HÜCRE 10: TEST / ÇIKARIM FONKSİYONU
# ============================================================

class MathTester:
    """Eğitilmiş modeli test etmek için yardımcı sınıf."""
    
    def __init__(self, model, tokenizer, config: TrainingConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
    
    def ask(self, question: str, show_thinking: bool = True) -> str:
        """Tek bir soru sor."""
        messages = [
            {"role": "user", "content": question},
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.ENABLE_THINKING,
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.GEN_MAX_NEW_TOKENS,
                temperature=self.config.GEN_TEMPERATURE,
                top_p=self.config.GEN_TOP_P,
                top_k=self.config.GEN_TOP_K,
                repetition_penalty=self.config.GEN_REPETITION_PENALTY,
                do_sample=True,
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=False,
        )
        
        return parse_model_response(response, show_thinking=show_thinking)
    
    def test_batch(self, questions: List[str], show_thinking: bool = True):
        """Bir grup soruyu test et."""
        print("\n" + "=" * 60)
        print("TEST SORULARI")
        print("=" * 60)
        
        for i, q in enumerate(questions, 1):
            print(f"\n{'─' * 60}")
            print(f"SORU {i}: {q}")
            print(f"{'─' * 60}")
            answer = self.ask(q, show_thinking=show_thinking)
            print(f"CEVAP: {answer}")
            print()

# ============================================================
# HÜCRE 11: ANA EĞİTİM PİPELINE'I
# ============================================================

def run_training(config: Optional[TrainingConfig] = None):
    """
    Ana eğitim pipeline'ı.
    Tüm adımları sırasıyla çalıştırır.
    """
    if config is None:
        config = TrainingConfig()
    require_training_dependencies()
    
    print("\n" + "#" * 60)
    print("# GEMMA-4-E2B-it | TÜRKÇE MATEMATİK CoT FINE-TUNING")
    print("# A100 GPU Optimized")
    print("#" * 60)
    
    # 1. W&B
    init_wandb(config)
    
    # 2. Veri
    train_dataset, eval_dataset = load_and_prepare_data(config)
    
    # 3. Model + Tokenizer
    model, tokenizer = load_model_and_tokenizer(config)
    
    # 4. LoRA
    model = setup_lora(config, model)
    
    # 5. Veri formatlama
    print("\n" + "=" * 60)
    print("VERİ FORMATLANIYOR")
    print("=" * 60)
    
    format_func = create_formatting_func(config, tokenizer)
    
    train_dataset = train_dataset.map(
        format_func,
        remove_columns=train_dataset.column_names,
        num_proc=4,
        desc="Eğitim seti formatlanıyor",
    )
    eval_dataset = eval_dataset.map(
        format_func,
        remove_columns=eval_dataset.column_names,
        num_proc=4,
        desc="Eval seti formatlanıyor",
    )
    
    # Örnek göster
    print(f"\n  Örnek eğitim metni (ilk 500 karakter):")
    print(f"  {'─' * 50}")
    print(f"  {train_dataset[0]['text'][:500]}")
    print(f"  {'─' * 50}")
    
    # Token istatistikleri
    train_lengths = [len(tokenizer.encode(item["text"])) for item in train_dataset.select(range(min(1000, len(train_dataset))))]
    avg_len = np.mean(train_lengths)
    max_len = np.max(train_lengths)
    over_limit = sum(1 for l in train_lengths if l > config.MAX_SEQ_LENGTH)
    
    print(f"\n  Token istatistikleri (örnek 1000):")
    print(f"    Ortalama uzunluk: {avg_len:.0f}")
    print(f"    Maksimum uzunluk: {max_len}")
    print(f"    Limit aşan: {over_limit}")
    
    # 6. Eğitim argümanları
    effective_batch = config.BATCH_SIZE * config.GRADIENT_ACCUMULATION
    total_steps = (len(train_dataset) * config.NUM_EPOCHS) // effective_batch
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    
    print(f"\n" + "=" * 60)
    print("EĞİTİM PARAMETRELERİ")
    print("=" * 60)
    print(f"  Epochs: {config.NUM_EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Gradient accumulation: {config.GRADIENT_ACCUMULATION}")
    print(f"  Effective batch size: {effective_batch}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Warmup steps: {warmup_steps}")
    print(f"  Total steps: ~{total_steps}")
    print(f"  Max seq length: {config.MAX_SEQ_LENGTH}")
    print(f"  Packing: {config.USE_PACKING}")
    print(f"  Optimizer: {config.OPTIM}")
    print(f"  Precision: {'BF16' if config.USE_BF16 else 'FP16'}")
    print(f"  Gradient checkpointing: {config.GRADIENT_CHECKPOINTING}")
    
    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        warmup_ratio=config.WARMUP_RATIO,
        bf16=config.USE_BF16,
        fp16=config.USE_FP16,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        save_strategy=config.SAVE_STRATEGY,
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        eval_strategy=config.EVAL_STRATEGY,
        eval_steps=config.EVAL_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim=config.OPTIM,
        gradient_checkpointing=config.GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs=config.GRADIENT_CHECKPOINTING_KWARGS,
        report_to=config.REPORT_TO,
        remove_unused_columns=False,
        max_grad_norm=config.MAX_GRAD_NORM,
        weight_decay=config.WEIGHT_DECAY,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        push_to_hub=False,
        hub_model_id=None,
    )
    
    # 7. Trainer
    print(f"\n" + "=" * 60)
    print("TRAINER OLUŞTURULUYOR")
    print("=" * 60)
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        max_seq_length=config.MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=config.USE_PACKING,
        callbacks=[EvalLoggingCallback(), MemoryCallback()],
    )
    
    # 8. Eğitimi başlat
    print(f"\n" + "#" * 60)
    print("# EĞİTİM BAŞLIYOR")
    print("#" * 60)
    
    train_result = trainer.train()
    
    # 9. Sonuçları kaydet
    print(f"\n" + "=" * 60)
    print("EĞİTİM TAMAMLANDI - SONUÇLAR")
    print("=" * 60)
    
    metrics = train_result.metrics
    print(f"  Train loss: {metrics.get('train_loss', 'N/A')}")
    print(f"  Eval loss: {metrics.get('eval_loss', 'N/A')}")
    print(f"  Train runtime: {metrics.get('train_runtime', 'N/A')} saniye")
    print(f"  Samples/sec: {metrics.get('train_samples_per_second', 'N/A')}")
    
    # 10. Modeli kaydet
    adapter_path = os.path.join(config.OUTPUT_DIR, "final_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    
    print(f"\n  ✅ LoRA adapter kaydedildi: {adapter_path}")
    print(f"  ✅ Tokenizer kaydedildi: {adapter_path}")
    
    # 11. Tester oluştur ve test et
    tester = MathTester(model, tokenizer, config)
    
    test_questions = [
        "Bir çiftlikte 15 tavuk ve 8 koyun vardır. Tavukların ve koyunların toplam ayak sayısı kaçtır?",
        "Ayşe bir kitap okuyor. Kitabın 120 sayfası var. Ayşe ilk gün 35 sayfa, ikinci gün 42 sayfa okudu. Kitabın kaç sayfası kaldı?",
        "Bir markette bir kilogram elma 8 TL ve bir kilogram armut 10 TL'dir. Ali 2 kilogram elma ve 3 kilogram armut aldı. Ali kaç TL ödedi?",
    ]
    
    tester.test_batch(test_questions, show_thinking=True)
    
    # 12. W&B finish
    if config.REPORT_TO == "wandb":
        wandb.finish()
        print("\n  ✅ W&B session kapatıldı")
    
    print(f"\n" + "#" * 60)
    print("# EĞİTİM TAMAMEN TAMAMLANDI")
    print("#" * 60)
    
    return trainer, tester

# ============================================================
# HÜCRE 12: MERGE ADAPTER (İSTEĞE BAĞLI)
# ============================================================

def merge_adapter(config: TrainingConfig):
    """
    LoRA adapter'ını base model ile birleştir.
    Tam model çıkarımı için gerekli.
    """
    print("\n" + "=" * 60)
    print("LoRA ADAPTER BASE MODEL İLE BİRLEŞTİRİLİYOR")
    print("=" * 60)
    
    adapter_path = os.path.join(config.OUTPUT_DIR, "final_adapter")
    merged_path = os.path.join(config.OUTPUT_DIR, "merged_model")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    merged = peft_model.merge_and_unload()
    
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    
    print(f"  ✅ Birleştirilmiş model kaydedildi: {merged_path}")
    
    return merged, tokenizer

# ============================================================
# HÜCRE 13: HUGGING FACE HUB'A YÜKLEME (İSTEĞE BAĞLI)
# ============================================================

def push_to_hub(config: TrainingConfig, repo_name: str):
    """
    Eğitilmiş modeli Hugging Face Hub'a yükle.
    """
    from huggingface_hub import login
    
    print(f"\n" + "=" * 60)
    print(f"HUGGING FACE HUB'A YÜKLENİYOR: {repo_name}")
    print("=" * 60)
    
    # HF_TOKEN environment variable'dan okunur
    login(token=os.environ.get("HF_TOKEN"))
    
    adapter_path = os.path.join(config.OUTPUT_DIR, "final_adapter")
    
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    
    peft_model = PeftModel.from_pretrained(model, adapter_path)
    
    peft_model.push_to_hub(repo_name)
    tokenizer.push_to_hub(repo_name)
    
    print(f"  ✅ Model yüklendi: https://huggingface.co/{repo_name}")

# ============================================================
# HÜCRE 14: ÇALIŞTIRMA
# ============================================================

if __name__ == "__main__":
    # Yapılandırmayı özelleştir
    config = TrainingConfig()
    
    # İsterseniz burada override yapın:
    # config.LORA_R = 128
    # config.NUM_EPOCHS = 7
    # config.LEARNING_RATE = 5e-5
    
    trainer, tester = run_training(config)
