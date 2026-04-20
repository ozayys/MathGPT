import argparse
import json
from fractions import Fraction

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:  # pragma: no cover - runtime dependency guard
    torch = None
    AutoTokenizer = AutoModelForCausalLM = None

try:
    from peft import PeftModel
except ImportError:  # pragma: no cover - runtime dependency guard
    PeftModel = None


def require_eval_dependencies():
    if None in (torch, AutoTokenizer, AutoModelForCausalLM, PeftModel):
        raise ImportError("transformers, torch ve peft paketleri evaluation icin kurulu olmali.")


def parse_model_response(response, show_thinking=False):
    if show_thinking:
        return response.strip()
    if "<|channel>thought" in response:
        for marker in ["<channel|>", "<|channel|>", "<turn|>"]:
            if marker in response:
                return response.split(marker, 1)[1].strip()
        import re
        for pattern in [r'(?:final answer|cevap)[:\s]+(.+?)(?:\n|$)', r'(?:the final answer is)[:\s]+(.+?)(?:\n|$)']:
            m = re.search(pattern, response.lower())
            if m:
                return m.group(1).strip()
    return response.strip()
    # Gemma 4: <|channel>thought ... <channel|>  (bazen model kapatma marker'ı üretmeyebilir)
    if "<|channel>thought" in response:
        for marker in ["<channel|>", "<|channel|>", "<turn|>"]:
            if marker in response:
                return response.split(marker, 1)[1].strip()
        # Kapatma marker'ı yoksa, "Final Answer" veya "Cevap:" sonrasını dene
        import re
        for pattern in [r'(?:final answer|cevap)[:\s]+(.+?)(?:\n|$)', r'(?:the final answer is)[:\s]+(.+?)(?:\n|$)']:
            m = re.search(pattern, response.lower())
            if m:
                return m.group(1).strip()
    return response.strip()


def _find_answer_in_thinking(text):
    """Düşünce bloğu içinden cevabı çıkar."""
    import re
    lines = text.strip().split('\n')
    
    # Ters sırada tara
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
            
        # "Final Answer: 53", "Cevap: 53", "Answer: 53"
        lowered = stripped.lower()
        for marker in ["final answer:", "cevap:", "answer:", "sonuç:"]:
            if marker in lowered:
                after = stripped[lowered.find(marker) + len(marker):].strip()
                nums = _extract_numbers(after)
                if nums:
                    return nums[-1][1]
        
        # "The final answer is 53"
        match = re.search(r'final answer is[:\s]+(-?\d+(?:[.,]\d+)?)', lowered)
        if match:
            nums = _extract_numbers(match.group(1))
            if nums:
                return nums[0][1]
        
        # "X = 70" veya "Thursday = 70"
        if '=' in stripped and not stripped.startswith('='):
            after_eq = stripped.split('=', 1)[1].strip()
            nums = _extract_numbers(after_eq)
            if nums:
                return nums[-1][1]
        
        # Liste marker'ı değilse son sayıyı al
        nums = _extract_numbers(stripped)
        if nums:
            if not (re.match(r'^\d+[\.)]\s', stripped) and len(nums) == 1):
                return nums[-1][1]
    
    return None


def _extract_numbers(text):
    """Metinden tüm sayıları (kesirler dahil) çıkar ve normalize et."""
    import re
    results = []
    # Önce kesirleri dene: 1/2, -3/4
    fractions = re.findall(r'-?\d+\s*/\s*\d+', text)
    for frac in fractions:
        frac_clean = frac.replace(" ", "")
        results.append((frac, frac_clean))
    # Sonra normal sayıları dene — ama kesirlerin içindeki sayıları atla
    # Kesirleri geçici olarak boşlukla değiştir
    text_no_frac = text
    for frac in fractions:
        text_no_frac = text_no_frac.replace(frac, ' ')
    numbers = re.findall(r'-?\d+(?:[.,]\d+)?', text_no_frac)
    for num in numbers:
        original = num
        if ',' in num and '.' in num:
            num = num.replace('.', '').replace(',', '.')
        elif ',' in num:
            num = num.replace(',', '.')
        elif '.' in num:
            parts = num.split('.')
            if len(parts) == 2 and len(parts[-1]) <= 2:
                pass  # ondalık
            else:
                num = num.replace('.', '')
        results.append((original, num))
    return results


def extract_final_answer(text):
    import re

    # 1. Düşünce bloğu varsa ayır
    thinking_text = ""
    response_text = text
    if "<|channel>thought" in text:
        for marker in ["<channel|>", "<|channel|>", "<turn|>"]:
            if marker in text:
                parts = text.split(marker, 1)
                thinking_text = parts[0]
                response_text = parts[1] if len(parts) > 1 else ""
                break
        if not thinking_text:
            thinking_text = text
            response_text = ""

    # 2. Önce düşünce bloğunda cevap ara (model genelde burada verir)
    if thinking_text:
        answer = _find_answer_in_thinking(thinking_text)
        if answer:
            return answer
    
    # 3. Sonra response kısmında ara
    if response_text:
        answer = _find_answer_in_thinking(response_text)
        if answer:
            return answer
    
    # 4. Son çare: tüm metindeki son sayı
    nums = _extract_numbers(text)
    if nums:
        return nums[-1][1]

    return text.strip()


def _normalize_answer_text(text):
    return " ".join(str(text).strip().lower().split())


def _coerce_fraction(text):
    text = _normalize_answer_text(text).replace(",", ".")
    if not text:
        return None
    try:
        return Fraction(text)
    except Exception:
        return None


def is_correct_answer(expected, predicted, aliases):
    normalized_predicted = _normalize_answer_text(extract_final_answer(predicted))
    candidates = [_normalize_answer_text(expected)] + [_normalize_answer_text(alias) for alias in aliases]
    if normalized_predicted in candidates:
        return True

    predicted_fraction = _coerce_fraction(normalized_predicted)
    if predicted_fraction is None:
        return False

    for candidate in candidates:
        candidate_fraction = _coerce_fraction(candidate)
        if candidate_fraction is not None and candidate_fraction == predicted_fraction:
            return True
    return False


def summarize_results(rows):
    total = len(rows)
    correct = sum(1 for row in rows if row["is_correct"])
    empty_responses = sum(1 for row in rows if not row["raw_response"].strip())
    accuracy = (correct / total) if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "empty_responses": empty_responses,
    }


def format_preview_row(item, show_thinking=False):
    lines = [
        "-" * 60,
        f"Soru: {item['question']}",
        f"Beklenen: {item['expected_answer']}",
    ]
    if show_thinking:
        lines.append(f"Ham çıktı: {item['raw_response']}")
    else:
        lines.append(f"Tahmin: {item['predicted_answer']}")
    lines.append(f"Doğru mu: {item['is_correct']}")
    return "\n".join(lines)


def load_eval_dataset(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_model_for_eval(base_model_id, adapter_path):
    require_eval_dependencies()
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


def generate_answer(model, tokenizer, question, enable_thinking=True, max_new_tokens=4096):
    # Zengin Turkce cikti icin talimatli prompt
    messages = [
        {"role": "system", "content": "Sen bir Turkce matematik ogretmenisin. Soruyu adim adim coz ve sonunda cevabi Turkce aciklamali olarak ver. Sadece sayi degil, nasil buldugunu da kisaca anlat."},
        {"role": "user", "content": f"{question}\n\nCozum adimlarini Turkce olarak yaz ve sonunda cevabi acikla."},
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


def run_evaluation(base_model_id, adapter_path, eval_dataset_path, enable_thinking=True, max_new_tokens=256):
    model, tokenizer = load_model_for_eval(base_model_id, adapter_path)
    dataset = load_eval_dataset(eval_dataset_path)
    rows = []

    for item in dataset:
        raw_response = generate_answer(
            model,
            tokenizer,
            item["question"],
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
        )
        rows.append({
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "predicted_answer": extract_final_answer(raw_response),
            "raw_response": raw_response,
            "is_correct": is_correct_answer(
                item["expected_answer"],
                raw_response,
                item.get("aliases", []),
            ),
        })

    return summarize_results(rows), rows


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 matematik evaluation betigi")
    parser.add_argument("--base-model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--eval-dataset", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--show-thinking", action="store_true")
    args = parser.parse_args()

    summary, rows = run_evaluation(
        base_model_id=args.base_model_id,
        adapter_path=args.adapter_path,
        eval_dataset_path=args.eval_dataset,
        enable_thinking=True,  # Model dusunce bloguyla calissin
        max_new_tokens=args.max_new_tokens,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    preview = rows[:5]
    for item in preview:
        print(format_preview_row(item, show_thinking=args.show_thinking))


if __name__ == "__main__":
    main()
