"""
Türkçe Matematik Veri Setlerini JSONL Formatına Dönüştürme Scripti
Fine-tuning için Qwen2.5-Math-1.5B uyumlu format:
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
"""

import json
import re
import os
from datasets import load_dataset

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_latex(text):
    """LaTeX formüllerini daha okunabilir metne dönüştür."""
    text = re.sub(r'\$\$(.+?)\$\$', lambda m: m.group(1).strip(), text, flags=re.DOTALL)
    text = re.sub(r'\$(.+?)\$', lambda m: m.group(1).strip(), text)
    text = re.sub(r'\\frac\s*{([^{}]+)}\s*{([^{}]+)}', r'(\1 / \2)', text)
    text = re.sub(r'\\sqrt\s*{([^{}]+)}', r'karekök(\1)', text)
    text = re.sub(r'\\text\s*{([^{}]+)}', r'\1', text)
    text = re.sub(r'\\mathrm\s*{([^{}]+)}', r'\1', text)
    text = re.sub(r'\\mathbf\s*{([^{}]+)}', r'\1', text)
    replacements = {
        r'\cdot': '×',
        r'\times': '×',
        r'\div': '÷',
        r'\neq': 'eşit değildir',
        r'\leq': 'küçük eşit',
        r'\geq': 'büyük eşit',
        r'\ne': 'eşit değildir',
        r'\approx': 'yaklaşık',
        r'\infty': 'sonsuz',
        r'\pi': 'pi',
        r'\circ': '°',
        r'\angle': 'açı',
        r'\triangle': 'üçgen',
        r'\rightarrow': '->',
        r'\left': '',
        r'\right': '',
        r'\alpha': 'alfa',
        r'\beta': 'beta',
        r'\gamma': 'gama',
        r'\delta': 'delta',
        r'\theta': 'teta',
        r'\lambda': 'lambda',
        r'\mu': 'mü',
        r'\sigma': 'sigma',
        r'\phi': 'fi',
        r'\omega': 'omega',
        r'\Delta': 'Delta',
        r'\Sigma': 'Sigma',
        r'\,': ' ',
        r'\;': ' ',
        r'\!': '',
        r'\\': ' ',
        r'\{': '{',
        r'\}': '}',
    }
    for latex, replacement in replacements.items():
        text = text.replace(latex, replacement)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_final_answer(text):
    """Yüzdeli ve operatörlü cevapları daha tutarlı ASCII benzeri biçime getir."""
    text = re.sub(r'(\d+)\{(\d+)\}', r'\1 / \2', text)
    text = re.sub(r'(\d+)\s*\*\s*%(\d+)', r'\1 x \2 / 100', text)
    text = re.sub(r'(\d+)\s*x\s*%(\d+)', r'\1 x \2 / 100', text, flags=re.IGNORECASE)
    text = re.sub(r'%\s*(\d+)', r'\1 / 100', text)
    text = text.replace('*', ' x ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def renumber_step_markers(text):
    """Var olan numaralı adımları soldan sağa yeniden sırala."""
    counter = 0

    def repl(match):
        nonlocal counter
        counter += 1
        return f"{match.group(1)}{counter}) "

    return re.sub(r'(^|(?<=[\.\?!]\s)|(?<=\n))\d+\)\s+', repl, text)


def format_reasoning_trace(reasoning):
    """Cümleleri tekrar numaralamadan reasoning çıktısını adımlara ayır."""
    reasoning = re.sub(r'Öğretmen:\s*', '', reasoning)
    reasoning = re.sub(r'Öğrenci:\s*', '', reasoning)
    reasoning = re.sub(r'(\d+)[\.)]\s*Adım:', 'Adım:', reasoning)
    sentences = re.split(r'(?<=[.!?])\s+', reasoning)
    cleaned = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence = re.sub(r'^\d+[\.)]\s*', '', sentence)
        cleaned.append(sentence)

    if not cleaned:
        return normalize_final_answer(reasoning.strip())

    formatted = "Soruyu adım adım çözelim. "
    for i, sentence in enumerate(cleaned, 1):
        formatted += f"{i}) {normalize_final_answer(sentence)} "
    return renumber_step_markers(formatted.strip())


def get_single_dataset_output_path(output_dir):
    """Tek tutulacak eğitim veri setinin çıktı yolunu döndür."""
    return os.path.join(output_dir, 'turkish_gsm8k.jsonl')


def deduplicate_records_by_question(records):
    """Aynı user sorusuna sahip yinelenen kayıtları ilk görüleni koruyarak temizle."""
    seen = set()
    deduped = []
    for record in records:
        question = record["messages"][0]["content"].strip()
        if question in seen:
            continue
        seen.add(question)
        deduped.append(record)
    return deduped


def process_easy_medium_dataset(dataset_name, output_file):
    """erayalp/easy ve medium veri setlerini işle."""
    ds = load_dataset(dataset_name, split='train')
    records = []
    skipped = 0

    for row in ds:
        question = row['question'].strip()
        answer = row['answer'].strip()

        if not question or not answer:
            skipped += 1
            continue

        assistant_content = "Soruyu adım adım çözelim. " + answer

        record = {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"  {dataset_name}: {len(records)} kayıt yazıldı, {skipped} atlandı -> {output_file}")
    return len(records)


def process_gsm8k_turkish_dataset(output_file):
    """melihkagan/gsm8k-turkish-method-db-v2 veri setini işle."""
    ds = load_dataset('melihkagan/gsm8k-turkish-method-db-v2', split='train')
    records = []
    skipped = 0

    for row in ds:
        problem = row['problem_text'].strip()
        reasoning = row['reasoning_trace'].strip()

        if not problem or not reasoning:
            skipped += 1
            continue

        assistant_content = format_reasoning_trace(reasoning)

        record = {
            "messages": [
                {"role": "system", "content": "Sen bir Türkçe matematik öğretmenisin. Soruları sadece Türkçe düşün, adım adım çözümle ve sonunda cevabı Türkçe olarak ver. Çözüm adımlarını düşünce bloğu içinde yaz, sonra cevabı ayrıca belirt."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"  gsm8k-turkish-method-db-v2: {len(records)} kayıt yazıldı, {skipped} atlandı -> {output_file}")
    return len(records)


def process_turkish_gsm8k_direct(output_file):
    """berhaan/Turkish-gsm8k veri setini işle. GSM8K tam Türkçe çeviri."""
    ds = load_dataset('berhaan/Turkish-gsm8k', split='train')
    records = []
    skipped = 0

    for row in ds:
        question = row['question'].strip()
        answer = row['answer'].strip()

        if not question or not answer:
            skipped += 1
            continue

        # <<calculation>>result formatını temizle
        answer = re.sub(r'<<([^>]*)>>(\d+)', lambda m: m.group(2), answer)

        # #### NNN final answer formatını işaretle
        if '####' in answer:
            parts = answer.split('####')
            reasoning_part = parts[0].strip()
            final_answer = parts[1].strip() if len(parts) > 1 else ''
            reasoning_clean = normalize_final_answer(reasoning_part)
            answer_clean = normalize_final_answer(final_answer)
            assistant_content = f"<|channel>thought\nSoruyu Türkçe adım adım çözelim:\n\n1) Verilenleri belirleyelim.\n2) Hesaplamaları yapalım.\n{reasoning_clean}\n<channel|>\nCevap: {answer_clean}"
        else:
            reasoning_clean = normalize_final_answer(answer)
            # Cevap olarak son sayıyı çıkar
            numbers = re.findall(r'\d+(?:[.,]\d+)?', reasoning_clean)
            final_answer = numbers[-1] if numbers else reasoning_clean
            assistant_content = f"<|channel>thought\nSoruyu Türkçe adım adım çözelim:\n\n1) Verilenleri belirleyelim.\n2) Hesaplamaları yapalım.\n{reasoning_clean}\n<channel|>\nCevap: {final_answer}"

        record = {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"  Turkish-gsm8k: {len(records)} kayıt yazıldı, {skipped} atlandı -> {output_file}")
    return len(records)


def process_open_math_instruct_turkish(output_file):
    """oztrkoguz/Open_Math_Instruct_Turkish veri setini işle."""
    ds = load_dataset('oztrkoguz/Open_Math_Instruct_Turkish', split='train')
    records = []
    skipped = 0

    for row in ds:
        question = row['question'].strip()
        answer = row['answer'].strip()

        if not question or not answer:
            skipped += 1
            continue

        # LaTeX temizleme
        answer_clean = clean_latex(answer)

        assistant_content = f"Soruyu adım adım çözelim. {normalize_final_answer(answer_clean)}"

        record = {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"  Open_Math_Instruct_Turkish: {len(records)} kayıt yazıldı, {skipped} atlandı -> {output_file}")
    return len(records)


def process_olympiad_dataset(output_file, max_samples=None):
    """ituperceptron/turkish-math-186k olimpiyat veri setini işle."""
    ds = load_dataset('ituperceptron/turkish-math-186k', split='train')

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    records = []
    skipped = 0

    for row in ds:
        problem = row['problem'].strip()
        solution = row['solution'].strip()
        answer = row['answer'].strip()
        problem_valid = row['problem_is_valid']

        if problem_valid != 'Evet':
            skipped += 1
            continue

        if not problem or not solution:
            skipped += 1
            continue

        problem_clean = clean_latex(problem)
        solution_clean = clean_latex(solution)

        sentences = re.split(r'(?<=[.!?])\s+', solution_clean)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) > 0:
            formatted = "Soruyu adım adım çözelim. "
            for i, sent in enumerate(sentences, 1):
                formatted += f"{i}) {normalize_final_answer(sent)} "

            if answer and answer != 'İspat':
                formatted += f"Cevap: {normalize_final_answer(answer)}"
            else:
                formatted = formatted.rstrip()
                if not formatted.endswith("Cevap:"):
                    formatted += " Bu şekilde ispat tamamlanır."

            assistant_content = formatted.strip()
        else:
            assistant_content = f"Soruyu adım adım çözelim. {normalize_final_answer(solution_clean)}"

        record = {
            "messages": [
                {"role": "user", "content": problem_clean},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"  turkish-math-186k: {len(records)} kayıt yazıldı, {skipped} atlandı -> {output_file}")
    return len(records)


def merge_jsonl_files(file_list, output_file):
    """Birden fazla JSONL dosyasını birleştir."""
    records = []
    for file_path in file_list:
        with open(file_path, 'r', encoding='utf-8') as in_f:
            for line in in_f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    records = deduplicate_records_by_question(records)

    with open(output_file, 'w', encoding='utf-8') as out_f:
        for record in records:
            out_f.write(json.dumps(record, ensure_ascii=False) + '\n')

    total = len(records)
    print(f"  Birleştirildi: {total} kayıt -> {output_file}")
    return total


def validate_jsonl(file_path, sample_count=3):
    """JSONL dosyasını doğrula ve örnek göster."""
    print(f"\n=== Doğrulama: {file_path} ===")

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print(f"  Toplam satır: {len(lines)}")

    errors = 0
    for i, line in enumerate(lines[:sample_count]):
        try:
            record = json.loads(line.strip())
            assert 'messages' in record
            assert len(record['messages']) == 2
            assert record['messages'][0]['role'] == 'user'
            assert record['messages'][1]['role'] == 'assistant'
            print(f"\n  Örnek {i+1}:")
            print(f"    User: {record['messages'][0]['content'][:120]}...")
            print(f"    Assistant: {record['messages'][1]['content'][:200]}...")
        except (json.JSONDecodeError, AssertionError, KeyError) as e:
            errors += 1
            print(f"  HATA satır {i+1}: {e}")

    if errors == 0:
        print(f"\n  ✅ İlk {min(sample_count, len(lines))} örnek geçerli formatda")

    return len(lines), errors


def main():
    print("=" * 60)
    print("Türkçe GSM8K Veri Seti -> JSONL Dönüştürücü")
    print("=" * 60)

    print("\n[1/1] Turkish-gsm8k (berhaan) işleniyor...")
    gsm8k_direct_count = process_turkish_gsm8k_direct(
        get_single_dataset_output_path(OUTPUT_DIR)
    )

    print("\n" + "=" * 60)
    print("DOĞRULAMA")
    print("=" * 60)

    all_files = [get_single_dataset_output_path(OUTPUT_DIR)]
    for f in all_files:
        validate_jsonl(f)

    print("\n" + "=" * 60)
    print("ÖZET")
    print("=" * 60)
    print(f"  turkish_gsm8k.jsonl:                  {gsm8k_direct_count} kayıt")
    print(f"\n  Çıktı dizini: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
