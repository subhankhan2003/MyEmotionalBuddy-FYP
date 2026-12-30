import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from llm_service import LLMError
from model_services.emotion_service import EmotionService


class TextNormalizationTests(unittest.TestCase):
    def _assert_classifier_receives_normalized_text(
        self,
        original_text: str,
        normalized_text: str,
    ) -> None:
        with (
            patch(
                "model_services.emotion_service.llm_service.generate",
                new_callable=AsyncMock,
                return_value=normalized_text,
            ) as generate,
            patch(
                "model_services.emotion_service.text_emotion_service.predict",
                return_value={
                    "modality": "text",
                    "emotion": "sadness",
                    "confidence": 0.8,
                    "scores": {"sadness": 0.8, "joy": 0.2},
                    "model_name": "test-model",
                },
            ) as predict,
        ):
            result = asyncio.run(EmotionService().predict_text(original_text))

        generate.assert_awaited_once()
        self.assertIn(original_text, generate.await_args.args[0])
        predict.assert_called_once_with(normalized_text)
        self.assertEqual(result["emotion"], "sadness")

    def test_urdu_is_translated_before_emotion_classification(self):
        self._assert_classifier_receives_normalized_text(
            "مجھے آج بہت برا محسوس ہوا",
            "I felt very bad today.",
        )

    def test_broken_english_is_corrected_before_emotion_classification(self):
        self._assert_classifier_receives_normalized_text(
            "i had a bad day my exam didnt went well",
            "I had a bad day; my exam did not go well.",
        )

    def test_empty_normalization_is_rejected(self):
        with (
            patch(
                "model_services.emotion_service.llm_service.generate",
                new_callable=AsyncMock,
                return_value="  ",
            ),
            patch(
                "model_services.emotion_service.text_emotion_service.predict"
            ) as predict,
        ):
            with self.assertRaisesRegex(LLMError, "empty normalized text"):
                asyncio.run(EmotionService().predict_text("Some entry"))

        predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
