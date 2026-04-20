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
    if "<|channel>thought" in response and "<|channel|>" in response:
        return response.split("<|channel|>", 1)[1].strip()
    return response.strip()


def extract_final_answer(text):
    text = parse_model_response(text, show_thinking=False)
    import re

    lowered = text.lower()
    for marker in ["cevap:", "final answer:", "answer:"]:
        idx = lowered.rfind(marker)
        if idx != -1:
            text = text[idx + len(marker):].strip()
            break

    cleaned = re.sub(r'<[^>]+>', '', text)
    cleaned = re.sub(r'[*_#`]', '', cleaned)
    cleaned = cleaned.strip()

    fractions = re.findall(r'-?\d+\s*/\s*\d+', cleaned)
    if fractions:
        return fractions[-1].replace(" ", "")

    numbers = re.findall(r'-?\d+(?:[.,]\d+)?', cleaned)
    if numbers:
        last = numbers[-1].replace(',', '.')
        if '.' in last:
            parts = last.split('.')
            if len(parts[-1]) <= 2:
                return last
            return parts[0]
        return last

    return cleaned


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
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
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


def generate_answer(model, tokenizer, question, enable_thinking=True, max_new_tokens=256):
    messages = [{"role": "user", "content": question}]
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
        enable_thinking=args.show_thinking,
        max_new_tokens=args.max_new_tokens,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    preview = rows[:5]
    for item in preview:
        print(format_preview_row(item, show_thinking=args.show_thinking))


if __name__ == "__main__":
    main()
