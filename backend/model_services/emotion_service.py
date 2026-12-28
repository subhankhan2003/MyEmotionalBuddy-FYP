from datetime import datetime, timezone

from starlette.concurrency import run_in_threadpool

from model_services.face_emotion_service import face_emotion_service
from model_services.model_loader import model_state
from model_services.text_emotion_service import text_emotion_service
from model_services.voice_emotion_service import voice_emotion_service


class EmotionService:
    async def predict_text(self, text: str) -> dict:
        return self._format(await run_in_threadpool(text_emotion_service.predict, text))

    async def predict_face(self, image_bytes: bytes) -> dict:
        return self._format(
            await run_in_threadpool(face_emotion_service.predict, image_bytes)
        )

    async def predict_voice(self, audio_bytes: bytes) -> dict:
        return self._format(
            await run_in_threadpool(voice_emotion_service.predict, audio_bytes)
        )

    @staticmethod
    def health() -> dict:
        return model_state.health()

    @staticmethod
    def _format(prediction: dict) -> dict:
        return {
            **prediction,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }


emotion_service = EmotionService()