import io
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ml.voice_preprocessing import extract_voice_features
from model_services.model_loader import MODEL_ROOT, _load_voice, model_state
from model_services.voice_emotion_service import voice_emotion_service


def make_wav(sample_rate=16000, duration=1.25):
    time = np.arange(round(sample_rate * duration), dtype=np.float32) / sample_rate
    waveform = 0.2 * np.sin(2 * np.pi * 220 * time)
    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="WAV")
    return buffer.getvalue()


class VoiceEmotionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint = MODEL_ROOT / "voice" / "voice_emotion_model.pth"
        if not checkpoint.is_file():
            raise unittest.SkipTest("Voice checkpoint is not present.")
        _load_voice()

    def test_checkpoint_preprocessing_resamples_pads_and_normalizes(self):
        features = extract_voice_features(
            make_wav(),
            model_state.voice_mfcc_config,
            model_state.voice_normalization,
        )
        self.assertEqual(tuple(features.shape), (1, 173, 40))
        self.assertTrue(np.isfinite(features.numpy()).all())

    def test_trained_checkpoint_predicts_with_all_checkpoint_labels(self):
        result = voice_emotion_service.predict(make_wav())
        self.assertEqual(result["modality"], "voice")
        self.assertEqual(result["model_name"], "voice_emotion_model")
        self.assertEqual(set(result["scores"]), set(model_state.voice_labels))
        self.assertIn(result["emotion"], model_state.voice_labels)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()