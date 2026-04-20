import json
import unittest
from pathlib import Path


class EvalDatasetIntegrityTests(unittest.TestCase):
    def test_eval_questions_has_exactly_twenty_rows(self):
        rows = self._load_jsonl(Path("eval_questions.jsonl"))
        self.assertEqual(len(rows), 20)

    def test_eval_questions_are_unique(self):
        rows = self._load_jsonl(Path("eval_questions.jsonl"))
        questions = [row["question"].strip() for row in rows]
        self.assertEqual(len(questions), len(set(questions)))

    def test_eval_questions_do_not_overlap_with_training_dataset(self):
        eval_rows = self._load_jsonl(Path("eval_questions.jsonl"))
        train_rows = self._load_jsonl(Path("output/turkish_gsm8k.jsonl"))

        eval_questions = {row["question"].strip() for row in eval_rows}
        train_questions = {row["messages"][0]["content"].strip() for row in train_rows}

        overlap = eval_questions & train_questions
        self.assertEqual(overlap, set())

    @staticmethod
    def _load_jsonl(path):
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


if __name__ == "__main__":
    unittest.main()
