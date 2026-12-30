import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import verify_user
from routers import emotion_routes


class StubEmotionService:
    async def predict_text(self, _text):
        return {
            "modality": "text",
            "emotion": "joy",
            "confidence": 0.91,
            "scores": {"sadness": 0.02, "joy": 0.91, "love": 0.07},
            "model_name": "distilbert_emotion",
            "created_at": "2026-12-28T00:00:00+00:00",
        }

    async def predict_face(self, _image):
        return {
            "modality": "face",
            "emotion": "happy",
            "confidence": 0.9,
            "scores": {"happy": 0.9, "neutral": 0.1},
            "model_name": "face_emotion_model",
            "created_at": "2026-12-28T00:00:00+00:00",
        }

    async def predict_voice(self, _audio):
        return {
            "modality": "voice",
            "emotion": "calm",
            "confidence": 0.8,
            "scores": {"calm": 0.8, "happy": 0.2},
            "model_name": "voice_emotion_model",
            "created_at": "2026-12-28T00:00:00+00:00",
        }

    @staticmethod
    def health():
        return {
            "ready": True,
            "models": {
                "text": {"ready": True},
                "face": {"ready": True},
                "voice": {"ready": True},
            },
        }


class EmotionApiTests(unittest.TestCase):
    def setUp(self):
        self.original_service = emotion_routes.emotion_service
        emotion_routes.emotion_service = StubEmotionService()
        self.app = FastAPI()
        self.app.include_router(emotion_routes.router)
        self.app.dependency_overrides[verify_user] = lambda: "verified-test-uid"
        self.client = TestClient(self.app)

    def tearDown(self):
        emotion_routes.emotion_service = self.original_service
        self.client.close()

    def test_text_prediction_returns_standardized_output(self):
        response = self.client.post("/emotion/text", json={"text": "I feel good"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            set(response.json()),
            {
                "modality",
                "emotion",
                "confidence",
                "scores",
                "model_name",
                "created_at",
            },
        )
        self.assertEqual(response.json()["emotion"], "joy")

    def test_text_normalization_failure_returns_retryable_error(self):
        from llm_service import LLMError

        class UnavailableTextService(StubEmotionService):
            async def predict_text(self, _text):
                raise LLMError("Gemini unavailable")

        emotion_routes.emotion_service = UnavailableTextService()
        response = self.client.post(
            "/emotion/text",
            json={"text": "آج میرا دن اچھا نہیں تھا"},
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("Please try again", response.json()["detail"])

    def test_protected_prediction_requires_authentication(self):
        app = FastAPI()
        app.include_router(emotion_routes.router)
        response = TestClient(app).post(
            "/emotion/text",
            json={"text": "I feel good"},
        )
        self.assertIn(response.status_code, (401, 403))

    def test_voice_upload_uses_multipart_and_returns_prediction(self):
        response = self.client.post(
            "/emotion/voice",
            files={"audio": ("sample.wav", b"wav content", "audio/wav")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["modality"], "voice")

    def test_face_upload_returns_prediction(self):
        response = self.client.post(
            "/emotion/face",
            files={"image": ("face.jpg", b"image content", "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["modality"], "face")

    def test_health_reports_individual_model_readiness(self):
        response = self.client.get("/emotion/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ready"])
        self.assertTrue(response.json()["models"]["face"]["ready"])

    def test_oversized_upload_is_rejected(self):
        response = self.client.post(
            "/emotion/face",
            files={
                "image": (
                    "large.jpg",
                    b"x" * (emotion_routes.MAX_IMAGE_BYTES + 1),
                    "image/jpeg",
                )
            },
        )
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()