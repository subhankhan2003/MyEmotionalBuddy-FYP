import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.face_model import load_face_model
from ml.text_model import load_text_model
from ml.voice_model import VoiceEmotionModel

logger = logging.getLogger("emotion.models")
MODEL_ROOT = Path(__file__).resolve().parents[1] / "ai_models"
inference_semaphore = threading.BoundedSemaphore(1)


@dataclass
class ModelState:
    text_model: Any = None
    text_tokenizer: Any = None
    text_labels: tuple[str, ...] = ()
    text_error: str | None = None
    face_model: Any = None
    face_labels: tuple[str, ...] = ()
    face_image_size: int | None = None
    face_error: str | None = None
    voice_model: Any = None
    voice_labels: tuple[str, ...] = ()
    voice_mfcc_config: dict[str, Any] | None = None
    voice_normalization: dict[str, np.ndarray] | None = None
    voice_error: str | None = None

    def health(self) -> dict[str, Any]:
        models = {
            "text": {"ready": self.text_model is not None},
            "face": {"ready": self.face_model is not None},
            "voice": {"ready": self.voice_model is not None},
        }
        for name, error in (
            ("text", self.text_error),
            ("face", self.face_error),
            ("voice", self.voice_error),
        ):
            if error:
                models[name]["error"] = error
        return {
            "ready": all(model["ready"] for model in models.values()),
            "models": models,
        }


model_state = ModelState()
_load_lock = threading.Lock()
_models_loaded = False


def _load_text() -> None:
    model, tokenizer = load_text_model(
        MODEL_ROOT / "text" / "distilbert_emotion"
    )
    id2label = model.config.id2label
    labels = tuple(
        id2label[index]
        if index in id2label
        else id2label[str(index)]
        for index in range(model.config.num_labels)
    )
    if len(labels) != 6:
        raise ValueError(f"Expected six text labels, found {len(labels)}.")
    model_state.text_model = model
    model_state.text_tokenizer = tokenizer
    model_state.text_labels = labels
    model_state.text_error = None


def _load_voice() -> None:
    checkpoint_path = MODEL_ROOT / "voice" / "voice_emotion_model.pth"
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["model_config"]
    labels = tuple(checkpoint["emotion_labels"])
    if len(labels) != int(config["num_classes"]):
        raise ValueError("Voice checkpoint labels do not match num_classes.")

    model = VoiceEmotionModel(
        input_size=int(config["input_size"]),
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_layers"]),
        num_classes=int(config["num_classes"]),
        bidirectional=bool(config["bidirectional"]),
        dropout=float(config.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    mfcc_config = dict(checkpoint["mfcc_config"])
    normalization = {
        key: np.asarray(value, dtype=np.float32)
        for key, value in checkpoint["normalization"].items()
    }
    if set(normalization) != {"mean", "std"}:
        raise ValueError(
            f"Unexpected voice normalization keys: {tuple(normalization)}"
        )
    if normalization["mean"].shape != (40,) or normalization["std"].shape != (40,):
        raise ValueError("Voice normalization mean/std must each contain 40 values.")
    if np.any(normalization["std"] == 0) or np.any(~np.isfinite(normalization["std"])):
        raise ValueError("Voice normalization std is invalid.")
    expected = {
        "input_size": int(config["input_size"]),
        "hidden_size": int(config["hidden_size"]),
        "num_layers": int(config["num_layers"]),
        "num_classes": int(config["num_classes"]),
        "bidirectional": bool(config["bidirectional"]),
    }
    if expected != {
        "input_size": 40,
        "hidden_size": 128,
        "num_layers": 2,
        "num_classes": 8,
        "bidirectional": True,
    }:
        raise ValueError(f"Unexpected voice model configuration: {expected}")
    if (
        int(mfcc_config["sample_rate"]) != 22050
        or float(mfcc_config["duration"]) != 4.0
        or int(mfcc_config["n_mfcc"]) != 40
        or int(mfcc_config["n_fft"]) != 2048
        or int(mfcc_config["hop_length"]) != 512
    ):
        raise ValueError(f"Unexpected voice MFCC configuration: {mfcc_config}")

    model_state.voice_model = model
    model_state.voice_labels = labels
    model_state.voice_mfcc_config = mfcc_config
    model_state.voice_normalization = normalization
    model_state.voice_error = None


def _load_face() -> None:
    model, labels, image_size = load_face_model(
        MODEL_ROOT / "face" / "face_emotion_model.pth"
    )
    model_state.face_model = model
    model_state.face_labels = labels
    model_state.face_image_size = image_size
    model_state.face_error = None


def load_models() -> ModelState:
    """Load each checkpoint once; one bad modality does not disable the others."""
    global _models_loaded
    with _load_lock:
        if _models_loaded:
            return model_state

        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        for name, loader in (("text", _load_text), ("voice", _load_voice)):
            try:
                loader()
            except Exception as exc:
                setattr(model_state, f"{name}_error", f"{type(exc).__name__}: {exc}")
                logger.exception("Failed to load %s emotion model", name)

        try:
            _load_face()
        except Exception as exc:
            model_state.face_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to load face emotion model")

        _models_loaded = True
        return model_state