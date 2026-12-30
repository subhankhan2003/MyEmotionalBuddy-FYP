import unittest
from types import SimpleNamespace

import torch

from ml.text_model import validate_text_model
from ml.text_preprocessing import tokenize_text


class TextEmotionModelTests(unittest.TestCase):
    def test_all_zero_pre_classifier_is_rejected(self):
        model = SimpleNamespace(
            pre_classifier=SimpleNamespace(weight=torch.zeros(4, 4))
        )

        with self.assertRaisesRegex(ValueError, "all-zero"):
            validate_text_model(model)

    def test_nonzero_pre_classifier_weights_are_accepted(self):
        model = SimpleNamespace(
            pre_classifier=SimpleNamespace(weight=torch.ones(4, 4))
        )

        validate_text_model(model)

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