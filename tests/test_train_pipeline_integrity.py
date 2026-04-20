import unittest

from train_gemma4_qlora import split_records


class TrainPipelineIntegrityTests(unittest.TestCase):
    def test_split_records_is_deterministic_for_same_seed(self):
        records = [{"id": i} for i in range(20)]
        train_a, eval_a = split_records(records, eval_ratio=0.2, seed=42)
        train_b, eval_b = split_records(records, eval_ratio=0.2, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(eval_a, eval_b)

    def test_split_records_shuffles_before_splitting(self):
        records = [{"id": i} for i in range(20)]
        train_records, eval_records = split_records(records, eval_ratio=0.2, seed=42)
        self.assertNotEqual(eval_records, records[:4])
        self.assertEqual(len(train_records), 16)
        self.assertEqual(len(eval_records), 4)


if __name__ == "__main__":
    unittest.main()
