import torch

from ml.face_preprocessing import preprocess_face_image
from model_services.model_loader import inference_semaphore, model_state


class FaceEmotionService:
    def predict(self, image_bytes: bytes) -> dict:
        model = model_state.face_model
        image_size = model_state.face_image_size
        if model is None or image_size is None or not model_state.face_labels:
            raise RuntimeError(model_state.face_error or "Face model is not ready.")

        image = preprocess_face_image(image_bytes, image_size)
        with inference_semaphore, torch.inference_mode():
            logits = model(image)[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        scores = dict(zip(model_state.face_labels, probabilities))
        emotion = max(scores, key=scores.get)
        return {
            "modality": "face",
            "emotion": emotion,
            "confidence": scores[emotion],
            "scores": scores,
            "model_name": "face_emotion_model",
        }


face_emotion_service = FaceEmotionService()