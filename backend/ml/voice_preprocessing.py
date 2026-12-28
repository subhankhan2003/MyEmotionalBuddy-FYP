from io import BytesIO
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch


def extract_voice_features(
    audio_bytes: bytes,
    mfcc_config: dict[str, Any],
    normalization: dict[str, Any],
) -> torch.Tensor:
    if not audio_bytes:
        raise ValueError("Audio file is empty.")

    target_rate = int(mfcc_config["sample_rate"])
    duration = float(mfcc_config["duration"])
    n_mfcc = int(mfcc_config["n_mfcc"])
    n_fft = int(mfcc_config["n_fft"])
    hop_length = int(mfcc_config["hop_length"])

    waveform, source_rate = sf.read(
        BytesIO(audio_bytes),
        dtype="float32",
        always_2d=True,
    )
    waveform = waveform.mean(axis=1)
    if waveform.size == 0:
        raise ValueError("Audio file contains no samples.")
    if not np.isfinite(waveform).all():
        raise ValueError("Audio file contains invalid sample values.")
    if source_rate != target_rate:
        waveform = librosa.resample(
            waveform,
            orig_sr=source_rate,
            target_sr=target_rate,
        )

    target_samples = round(target_rate * duration)
    waveform = waveform[:target_samples]
    if waveform.size < target_samples:
        waveform = np.pad(waveform, (0, target_samples - waveform.size))

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=target_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    ).T
    if mfcc.shape != (173, n_mfcc):
        raise ValueError(
            f"Unexpected MFCC shape {mfcc.shape}; expected (173, {n_mfcc})."
        )

    mean = np.asarray(normalization["mean"], dtype=np.float32)
    std = np.asarray(normalization["std"], dtype=np.float32)
    if np.any(std == 0):
        raise ValueError("Voice checkpoint contains zero normalization std.")
    normalized = (mfcc.astype(np.float32) - mean) / std
    return torch.from_numpy(np.ascontiguousarray(normalized)).unsqueeze(0)