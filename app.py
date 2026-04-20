"""
MathGPT - Gemma 4 Türkçe Matematik Asistanı
Streamlit GUI Uygulaması

Kullanım:
    streamlit run app.py

Gereksinimler:
    pip install streamlit transformers peft accelerate torch
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

st.set_page_config(
    page_title="MathGPT - Türkçe Matematik Asistanı",
    page_icon="🧮",
    layout="wide",
)

# ============================================================
# State Yönetimi
# ============================================================

@st.cache_resource(show_spinner="Model yükleniyor...")
def load_model(adapter_path: str, base_model_id: str = "google/gemma-4-E2B-it"):
    """LoRA adapter ve base modeli yükle."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    return model, tokenizer


def generate_answer(model, tokenizer, question: str, enable_thinking: bool = True, max_new_tokens: int = 4096):
    """Modelden Türkçe açıklamalı cevap al."""
    messages = [
        {"role": "system", "content": "Sen bir Türkçe matematik öğretmenisin. Soruyu adım adım çöz ve sonunda cevabı Türkçe açıklamalı olarak ver. Sadece sayı değil, nasıl bulduğunu da kısaca anlat."},
        {"role": "user", "content": f"{question}\n\nÇözüm adımlarını Türkçe olarak yaz ve sonunda cevabı açıkla."},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=False).strip()


def parse_response(response: str, show_thinking: bool = True):
    """Model çıktısını düzenle."""
    if show_thinking:
        return response
    if "<|channel>thought" in response:
        for marker in ["<channel|>", "<|channel|>", "<turn|>"]:
            if marker in response:
                return response.split(marker, 1)[1].strip()
    return response


# ============================================================
# Streamlit Arayüz
# ============================================================

def main():
    st.title("🧮 MathGPT - Türkçe Matematik Asistanı")
    st.markdown("*Gemma 4 üzerine fine-tune edilmiş Türkçe CoT matematik modeli*")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Ayarlar")

        st.markdown("📦 Model: `ozayyyy23/gemma4-turkish-math-cot`")

        adapter_path = st.text_input(
            "Adapter Path (HF Repo ID veya local)",
            value="ozayyyy23/gemma4-turkish-math-cot",
            help="Hugging Face repo ID veya yerel klasör yolu",
        )

        base_model = st.text_input(
            "Base Model",
            value="google/gemma-4-E2B-it",
            help="Hugging Face model ID",
        )

        max_new_tokens = st.slider(
            "Max Yeni Token",
            min_value=256,
            max_value=4096,
            value=4096,
            step=256,
            help="Modelin üretebileceği maksimum token sayısı",
        )

        show_thinking = st.checkbox(
            "Düşünce Zincirini Göster",
            value=True,
            help="Modelin içsel düşünce bloğunu da göster",
        )

        st.divider()
        st.info("💡 Modeli yükle butonuna bastıktan sonra soru sorabilirsiniz.")

        if st.button("🚀 Modeli Yükle", type="primary", use_container_width=True):
            with st.spinner("Model yükleniyor, lütfen bekleyin..."):
                try:
                    model, tokenizer = load_model(adapter_path, base_model)
                    st.session_state["model"] = model
                    st.session_state["tokenizer"] = tokenizer
                    st.success("✅ Model başarıyla yüklendi!")
                except Exception as e:
                    st.error(f"❌ Model yüklenirken hata: {e}")

    # Ana alan
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📝 Soru")
        question = st.text_area(
            "Matematik sorusunu buraya yazın:",
            placeholder="Örn: Bir okul gezisine 4 minibüsle gidiliyor. Her minibüste 12 öğrenci var. Geziye çıkan öğretmen sayısı 5 olduğuna göre geziye toplam kaç kişi katılmıştır?",
            height=150,
        )

        if st.button("🧠 Cevap Al", type="primary", use_container_width=True):
            if "model" not in st.session_state or "tokenizer" not in st.session_state:
                st.warning("⚠️ Önce sidebar'dan 'Modeli Yükle' butonuna basın.")
            elif not question.strip():
                st.warning("⚠️ Lütfen bir soru yazın.")
            else:
                with st.spinner("Model düşünüyor..."):
                    try:
                        raw_response = generate_answer(
                            st.session_state["model"],
                            st.session_state["tokenizer"],
                            question,
                            enable_thinking=True,
                            max_new_tokens=max_new_tokens,
                        )
                        st.session_state["last_response"] = raw_response
                        st.session_state["show_thinking"] = show_thinking
                    except Exception as e:
                        st.error(f"❌ Cevap alınırken hata: {e}")

    with col2:
        st.subheader("💬 Cevap")
        if "last_response" in st.session_state:
            response = st.session_state["last_response"]
            show_th = st.session_state.get("show_thinking", True)

            if show_th:
                # Thinking bloğu ve cevap ayrı göster
                if "<|channel>thought" in response:
                    parts = response.split("<channel|>", 1)
                    if len(parts) == 2:
                        thinking = parts[0].replace("<|channel>thought", "").strip()
                        answer = parts[1].strip()

                        with st.expander("🔍 Düşünce Zinciri", expanded=False):
                            st.text(thinking)

                        st.markdown(answer)
                    else:
                        st.markdown(response)
                elif "<|channel|>" in response:
                    parts = response.split("<|channel|>", 1)
                    if len(parts) == 2:
                        thinking = parts[0].replace("<|channel>thought", "").strip()
                        answer = parts[1].strip()

                        with st.expander("🔍 Düşünce Zinciri", expanded=False):
                            st.text(thinking)

                        st.markdown(answer)
                    else:
                        st.markdown(response)
                else:
                    st.markdown(response)
            else:
                st.markdown(parse_response(response, show_thinking=False))
        else:
            st.info("👈 Sol taraftan bir soru yazıp 'Cevap Al'a basın.")

    # Örnek sorular
    with st.expander("📚 Örnek Sorular", expanded=False):
        examples = [
            "Bir okul gezisine 4 minibüsle gidiliyor. Her minibüste 12 öğrenci var. Geziye çıkan öğretmen sayısı 5 olduğuna göre geziye toplam kaç kişi katılmıştır?",
            "Bir markette 3 kilogram elma, kilogramı 18 TL'den; 2 kilogram armut ise kilogramı 24 TL'den satılıyor. Bir müşteri bu ürünlerin tamamını alırsa kaç TL öder?",
            "Bir çiftlikte 9 koyun ve 7 tavuk vardır. Koyunların 4, tavukların 2 ayağı olduğuna göre toplam ayak sayısı kaçtır?",
        ]
        for i, ex in enumerate(examples, 1):
            st.markdown(f"**{i}.** {ex}")


if __name__ == "__main__":
    main()
