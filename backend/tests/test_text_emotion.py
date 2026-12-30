import unittest
from pathlib import Path

import torch

from ml.text_model import load_text_model
from ml.text_preprocessing import tokenize_text


class TextEmotionModelTests(unittest.TestCase):
    def test_local_checkpoint_tokenizes_and_returns_six_class_logits(self):
        model_dir = (
            Path(__file__).resolve().parents[1]
            / "ai_models"
            / "text"
            / "distilbert_emotion"
        )
        model, tokenizer = load_text_model(model_dir)
        id2label = model.config.id2label
        labels = tuple(
            id2label[i] if i in id2label else id2label[str(i)]
            for i in range(model.config.num_labels)
        )
        self.assertEqual(
            labels,
            ("sadness", "joy", "love", "anger", "fear", "surprise"),
        )

        inputs = tokenize_text(tokenizer, "I feel hopeful today.")
        self.assertNotIn("token_type_ids", inputs)
        with torch.inference_mode():
            logits = model(**inputs).logits
        self.assertEqual(tuple(logits.shape), (1, 6))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_empty_text_is_rejected(self):
        class Tokenizer:
            def __call__(self, *_args, **_kwargs):
                self.called = True

        tokenizer = Tokenizer()
        with self.assertRaisesRegex(ValueError, "empty"):
            tokenize_text(tokenizer, " \n ")
        self.assertFalse(hasattr(tokenizer, "called"))


if __name__ == "__main__":
    unittest.main()