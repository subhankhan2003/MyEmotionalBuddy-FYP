import io
import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from auth import verify_user
from ml.face_model import load_face_model
from ml.face_preprocessing import preprocess_face_image
from model_services.face_emotion_service import face_emotion_service
from model_services.model_loader import MODEL_ROOT, _load_face, model_state
from routers.emotion_routes import router


def make_image() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (96, 64), color=(120, 90, 70)).save(buffer, format="JPEG")
    return buffer.getvalue()


class FaceEmotionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _load_face()

    def test_checkpoint_loads_with_trained_classes_and_image_size(self):
        model, labels, image_size = load_face_model(
            MODEL_ROOT / "face" / "face_emotion_model.pth"
        )
        self.assertEqual(
            labels,
            ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"),
        )
        self.assertEqual(image_size, 48)
        self.assertFalse(model.training)

    def test_test_transform_produces_normalized_grayscale_input(self):
        white_image = io.BytesIO()
        Image.new("RGB", (80, 60), color="white").save(white_image, format="PNG")
        tensor = preprocess_face_image(white_image.getvalue(), 48)
        self.assertEqual(tuple(tensor.shape), (1, 1, 48, 48))
        self.assertTrue(np.isfinite(tensor.numpy()).all())
        self.assertTrue(np.allclose(tensor.numpy(), 1.0))

    def test_invalid_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "decode"):
            preprocess_face_image(b"not an image", 48)

    def test_checkpoint_predicts_with_all_trained_labels(self):
        result = face_emotion_service.predict(make_image())
        self.assertEqual(result["modality"], "face")
        self.assertEqual(result["model_name"], "face_emotion_model")
        self.assertEqual(set(result["scores"]), set(model_state.face_labels))
        self.assertIn(result["emotion"], model_state.face_labels)
        self.assertTrue(np.isfinite(result["confidence"]))
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)

    def test_face_api_returns_prediction_from_checkpoint(self):
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[verify_user] = lambda: "verified-test-uid"
        with TestClient(app) as client:
            response = client.post(
                "/emotion/face",
                files={"image": ("face.jpg", make_image(), "image/jpeg")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["modality"], "face")
        self.assertIn(response.json()["emotion"], model_state.face_labels)


if __name__ == "__main__":
    unittest.main()