from pathlib import Path
from typing import Any

import torch
from torch import nn

FACE_IMAGE_SIZE = 48


class FaceEmotionModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_face_model(
    checkpoint_path: Path,
) -> tuple[FaceEmotionModel, tuple[str, ...], int]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Face checkpoint not found: {checkpoint_path}")

    checkpoint: Any = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Face checkpoint must contain a metadata dictionary.")

    class_names = checkpoint.get("class_names")
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(name, str) and name for name in class_names)
    ):
        raise ValueError("Face checkpoint has invalid class_names metadata.")

    image_size = checkpoint.get("image_size")
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise ValueError("Face checkpoint has invalid image_size metadata.")
    if image_size != FACE_IMAGE_SIZE:
        raise ValueError(
            f"Expected face image size {FACE_IMAGE_SIZE}, found {image_size}."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Face checkpoint has no model_state_dict.")

    model = FaceEmotionModel(num_classes=len(class_names))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, tuple(class_names), image_size
