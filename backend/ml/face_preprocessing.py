class FacePreprocessingUnavailableError(RuntimeError):
    """Raised rather than applying unverified transformations to face inputs."""


def preprocess_face_image(_image_bytes: bytes):
    raise FacePreprocessingUnavailableError(
        "Face preprocessing is unavailable until the training notebook is provided."
    )