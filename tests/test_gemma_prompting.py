import importlib
import importlib.machinery
import sys
import types
import unittest
from types import SimpleNamespace


def _install_training_stubs():
    wandb = types.ModuleType("wandb")
    wandb.init = lambda *args, **kwargs: None
    wandb.finish = lambda *args, **kwargs: None
    wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)
    sys.modules.setdefault("wandb", wandb)


_install_training_stubs()
train_module = importlib.import_module("train_gemma4_qlora")
colab_module = importlib.import_module("colab_notebook")


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "formatted"


class GemmaPromptingTests(unittest.TestCase):
    def test_attention_fallback_uses_eager_without_flash_attn(self):
        self.assertEqual(colab_module.resolve_attention_implementation(False), "eager")

    def test_prompt_formatting_uses_enable_thinking_flag(self):
        tokenizer = FakeTokenizer()
        config = SimpleNamespace(ENABLE_THINKING=True)
        example = {
            "messages": [
                {"role": "user", "content": "Merhaba"},
                {"role": "assistant", "content": "Selam"},
            ]
        }

        result = train_module.create_prompt_formatting(example, tokenizer, config)

        self.assertEqual(result["text"], "formatted")
        messages, kwargs = tokenizer.calls[0]
        self.assertEqual(messages, example["messages"])
        self.assertTrue(kwargs["enable_thinking"])

    def test_parse_model_response_strips_thinking_channel(self):
        raw = "<|channel>thought\nGizli zincir\n<|channel|>Son cevap"
        self.assertEqual(colab_module.parse_model_response(raw, show_thinking=False), "Son cevap")


if __name__ == "__main__":
    unittest.main()
