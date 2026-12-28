from model_services.model_loader import model_state


class FaceEmotionService:
    def predict(self, _image_bytes: bytes) -> dict:
        raise RuntimeError(
            model_state.face_error
            or "Face emotion inference is unavailable pending verified training preprocessing."
        )


face_emotion_service = FaceEmotionService()