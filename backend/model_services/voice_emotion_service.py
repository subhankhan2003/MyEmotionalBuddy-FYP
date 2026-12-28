import torch

from ml.voice_preprocessing import extract_voice_features
from model_services.model_loader import inference_semaphore, model_state


class VoiceEmotionService:
    def predict(self, audio_bytes: bytes) -> dict:
        model = model_state.voice_model
        if (
            model is None
            or model_state.voice_mfcc_config is None
            or model_state.voice_normalization is None
        ):
            raise RuntimeError(model_state.voice_error or "Voice model is not ready.")

        features = extract_voice_features(
            audio_bytes,
            model_state.voice_mfcc_config,
            model_state.voice_normalization,
        )
        with inference_semaphore, torch.inference_mode():
            logits = model(features)[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        scores = dict(zip(model_state.voice_labels, probabilities))
        emotion = max(scores, key=scores.get)
        return {
            "modality": "voice",
            "emotion": emotion,
            "confidence": scores[emotion],
            "scores": scores,
            "model_name": "voice_emotion_model",
        }


voice_emotion_service = VoiceEmotionService()