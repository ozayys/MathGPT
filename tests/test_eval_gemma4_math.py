import unittest

from eval_gemma4_math import (
    format_preview_row,
    extract_final_answer,
    is_correct_answer,
    summarize_results,
)


class EvalGemma4MathTests(unittest.TestCase):
    def test_format_preview_row_shows_raw_response_when_thinking_enabled(self):
        item = {
            "question": "2+2 kaçtır?",
            "expected_answer": "4",
            "predicted_answer": "4",
            "raw_response": "Önce topluyorum. Cevap: 4",
            "is_correct": True,
        }
        rendered = format_preview_row(item, show_thinking=True)
        self.assertIn("Ham çıktı: Önce topluyorum. Cevap: 4", rendered)
        self.assertNotIn("Tahmin: 4", rendered)

    def test_format_preview_row_shows_prediction_by_default(self):
        item = {
            "question": "2+2 kaçtır?",
            "expected_answer": "4",
            "predicted_answer": "4",
            "raw_response": "Önce topluyorum. Cevap: 4",
            "is_correct": True,
        }
        rendered = format_preview_row(item, show_thinking=False)
        self.assertIn("Tahmin: 4", rendered)
        self.assertNotIn("Ham çıktı:", rendered)

    def test_extract_final_answer_prefers_cevap_marker(self):
        text = "Adım 1 ... Cevap: 42"
        self.assertEqual(extract_final_answer(text), "42")

    def test_extract_final_answer_understands_thinking_channel(self):
        text = "<|channel>thought\nGizli\n<|channel|>Cevap: 17"
        self.assertEqual(extract_final_answer(text), "17")

    def test_extract_final_answer_cleans_marker_tail_before_comparing(self):
        text = (
            "<|channel>thought\nGizli\n<|channel|>**Cevap:**\n\n"
            "Geziye toplam **53** kişi katılmıştır.<turn|>"
        )
        self.assertEqual(extract_final_answer(text), "53")

    def test_is_correct_answer_matches_numeric_equivalents(self):
        self.assertTrue(is_correct_answer("42", "42.0", []))
        self.assertTrue(is_correct_answer("0.5", "1/2", []))
        self.assertFalse(is_correct_answer("41", "42", []))

    def test_is_correct_answer_supports_aliases(self):
        self.assertTrue(is_correct_answer("Ankara", "ankara", ["ANKARA"]))

    def test_summarize_results_reports_accuracy(self):
        rows = [
            {"is_correct": True, "raw_response": "Cevap: 5"},
            {"is_correct": False, "raw_response": ""},
        ]
        summary = summarize_results(rows)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["empty_responses"], 1)
        self.assertAlmostEqual(summary["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
