from pathlib import Path


class FaceModelUnavailableError(RuntimeError):
    """The face checkpoint cannot be used until training preprocessing is known."""


def load_face_model(checkpoint_path: Path):
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Face checkpoint not found: {checkpoint_path}")
    raise FaceModelUnavailableError(
        "Face inference is disabled until its original training architecture "
        "and image preprocessing are verified."
    )