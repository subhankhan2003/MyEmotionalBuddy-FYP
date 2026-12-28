import unittest
from pathlib import Path

from ml.face_model import FaceModelUnavailableError, load_face_model
from ml.face_preprocessing import (
    FacePreprocessingUnavailableError,
    preprocess_face_image,
)


class FaceEmotionAvailabilityTests(unittest.TestCase):
    def test_checkpoint_is_present_but_model_loading_fails_closed(self):
        checkpoint = (
            Path(__file__).resolve().parents[1]
            / "ai_models"
            / "face"
            / "face_emotion_model.pth"
        )
        self.assertTrue(checkpoint.is_file())
        with self.assertRaises(FaceModelUnavailableError):
            load_face_model(checkpoint)

    def test_unverified_image_preprocessing_is_not_applied(self):
        with self.assertRaises(FacePreprocessingUnavailableError):
            preprocess_face_image(b"image bytes")


if __name__ == "__main__":
    unittest.main()