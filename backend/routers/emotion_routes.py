import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
import soundfile

from auth import verify_user
from llm_service import LLMError
from model_services.emotion_service import emotion_service

logger = logging.getLogger("emotion.api")
router = APIRouter(prefix="/emotion", tags=["emotion"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 15 * 1024 * 1024


class TextPredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


async def _read_upload(upload: UploadFile, limit: int) -> bytes:
    try:
        content = await upload.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(status_code=413, detail="Uploaded file is too large.")
        if not content:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")
        return content
    finally:
        await upload.close()


def _raise_model_error(modality: str, exc: RuntimeError):
    logger.error("%s emotion model is unavailable: %s", modality, exc)
    raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/health")
async def emotion_health():
    return emotion_service.health()


@router.post("/text")
async def predict_text(
    request: TextPredictionRequest,
    _uid: str = Depends(verify_user),
):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty.")
    try:
        return await emotion_service.predict_text(request.text)
    except LLMError as exc:
        logger.error("Text translation/correction failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Text translation and correction is unavailable. Please try again.",
        ) from exc
    except RuntimeError as exc:
        _raise_model_error("Text", exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/face")
async def predict_face(
    image: UploadFile = File(...),
    _uid: str = Depends(verify_user),
):
    image_bytes = await _read_upload(image, MAX_IMAGE_BYTES)
    try:
        return await emotion_service.predict_face(image_bytes)
    except RuntimeError as exc:
        _raise_model_error("Face", exc)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid image file: {exc}",
        ) from exc


@router.post("/voice")
async def predict_voice(
    audio: UploadFile = File(...),
    _uid: str = Depends(verify_user),
):
    audio_bytes = await _read_upload(audio, MAX_AUDIO_BYTES)
    try:
        return await emotion_service.predict_voice(audio_bytes)
    except soundfile.LibsndfileError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audio file: {exc}") from exc
    except RuntimeError as exc:
        _raise_model_error("Voice", exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audio file: {exc}") from exc