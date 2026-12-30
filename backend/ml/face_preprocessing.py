from io import BytesIO

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError


def preprocess_face_image(image_bytes: bytes, image_size: int) -> torch.Tensor:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            grayscale = image.convert("L").resize(
                (image_size, image_size),
                resample=Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(grayscale, dtype=np.float32).copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unable to decode the uploaded image.") from exc

    image_tensor = torch.from_numpy(pixels).div_(255.0)
    return image_tensor.sub_(0.5).div_(0.5).unsqueeze(0).unsqueeze(0)