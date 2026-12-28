import torch

from ml.text_preprocessing import tokenize_text
from model_services.model_loader import inference_semaphore, model_state


class TextEmotionService:
    def predict(self, text: str) -> dict:
        model = model_state.text_model
        tokenizer = model_state.text_tokenizer
        if model is None or tokenizer is None:
            raise RuntimeError(model_state.text_error or "Text model is not ready.")

        inputs = tokenize_text(
            tokenizer,
            text,
            max_length=int(model.config.max_position_embeddings),
        )
        with inference_semaphore, torch.inference_mode():
            logits = model(**inputs).logits[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        scores = dict(zip(model_state.text_labels, probabilities))
        emotion = max(scores, key=scores.get)
        return {
            "modality": "text",
            "emotion": emotion,
            "confidence": scores[emotion],
            "scores": scores,
            "model_name": "distilbert_emotion",
        }


text_emotion_service = TextEmotionService()