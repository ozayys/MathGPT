import unittest

from train_gemma4_qlora import Config


class TrainConfigDefaultsTests(unittest.TestCase):
    def test_gemma4_defaults_use_non_quantized_lora_path(self):
        config = Config()
        self.assertTrue(config.BF16 or config.FP16)
        self.assertEqual(config.MODEL_ID, "google/gemma-4-E2B-it")


if __name__ == "__main__":
    unittest.main()
