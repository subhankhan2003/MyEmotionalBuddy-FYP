from datetime import datetime, timezone

from starlette.concurrency import run_in_threadpool

from llm_service import LLMError, llm_service
from model_services.face_emotion_service import face_emotion_service
from model_services.model_loader import model_state
from model_services.text_emotion_service import text_emotion_service
from model_services.voice_emotion_service import voice_emotion_service
from prompt_service import prompt_service


class EmotionService:
    async def predict_text(self, text: str) -> dict:
        prompt = prompt_service.build_text_normalization_prompt(text)
        normalized_text = (await llm_service.generate(prompt)).strip()
        if not normalized_text:
            raise LLMError("Gemini returned empty normalized text.")
        prediction = await run_in_threadpool(
            text_emotion_service.predict,
            normalized_text,
        )
        return self._format(prediction)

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