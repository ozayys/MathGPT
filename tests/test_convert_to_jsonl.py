import unittest

from convert_to_jsonl import (
    clean_latex,
    format_reasoning_trace,
    deduplicate_records_by_question,
    get_single_dataset_output_path,
    normalize_final_answer,
    renumber_step_markers,
)


class ConvertToJsonlTests(unittest.TestCase):
    def test_clean_latex_preserves_fraction_meaning(self):
        text = r"Sonuc $\frac{18}{2}$ olur."
        self.assertIn("18 / 2", clean_latex(text))

    def test_format_reasoning_trace_removes_duplicate_step_numbers(self):
        trace = "1. Adım: İlk hesap. 2. Adım: İkinci hesap."
        formatted = format_reasoning_trace(trace)
        self.assertNotIn("1) 1.", formatted)
        self.assertIn("1) Adım: İlk hesap.", formatted)

    def test_normalize_final_answer_rewrites_percent_math(self):
        text = "24*%50 = 12"
        self.assertIn("24 x 50 / 100 = 12", normalize_final_answer(text))

    def test_single_dataset_output_path_is_turkish_gsm8k(self):
        self.assertEqual(
            get_single_dataset_output_path("/tmp/output"),
            "/tmp/output/turkish_gsm8k.jsonl",
        )

    def test_renumber_step_markers_makes_sequence_contiguous(self):
        text = "Soruyu adım adım çözelim. 1) İlk. 3) İkinci. 4) Üçüncü."
        self.assertEqual(
            renumber_step_markers(text),
            "Soruyu adım adım çözelim. 1) İlk. 2) İkinci. 3) Üçüncü.",
        )

    def test_renumber_step_markers_does_not_touch_math_parentheses(self):
        text = "Noa için (2 × 30 = 60) ve sonuç (30 + 60 = 90)'dır."
        self.assertEqual(renumber_step_markers(text), text)

    def test_deduplicate_records_by_question_keeps_first_occurrence(self):
        records = [
            {"messages": [{"role": "user", "content": "Soru A"}, {"role": "assistant", "content": "Cevap 1"}]},
            {"messages": [{"role": "user", "content": "Soru A"}, {"role": "assistant", "content": "Cevap 2"}]},
            {"messages": [{"role": "user", "content": "Soru B"}, {"role": "assistant", "content": "Cevap 3"}]},
        ]
        deduped = deduplicate_records_by_question(records)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["messages"][1]["content"], "Cevap 1")


if __name__ == "__main__":
    unittest.main()
