"""Lazy-loaded text and speech expression classifiers."""

from __future__ import annotations

from io import BytesIO
from threading import Lock
import wave

import numpy as np

TEXT_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"
SPEECH_MODEL_ID = "superb/wav2vec2-base-superb-er"

try:
    import torch
    from transformers import AutoModelForAudioClassification, AutoModelForSequenceClassification
    from transformers import AutoFeatureExtractor, AutoTokenizer
except ImportError as exc:
    torch = None
    AutoModelForAudioClassification = AutoModelForSequenceClassification = None
    AutoFeatureExtractor = AutoTokenizer = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

_model_lock = Lock()
_text_tokenizer = None
_text_model = None
_speech_feature_extractor = None
_speech_model = None


class ModelUnavailable(RuntimeError):
    """Raised when optional transformer dependencies are not installed."""


def _require_dependencies():
    if _IMPORT_ERROR is not None:
        raise ModelUnavailable("Text and speech models need the optional dependencies. Install them with: python -m pip install -r requirements-multimodal.txt") from _IMPORT_ERROR


def modality_status():
    if _IMPORT_ERROR is not None:
        return {
            "text": {"status": "dependencies_missing", "model": TEXT_MODEL_ID},
            "speech": {"status": "dependencies_missing", "model": SPEECH_MODEL_ID},
        }
    return {
        "text": {"status": "loads_on_first_use", "model": TEXT_MODEL_ID},
        "speech": {"status": "loads_on_first_use", "model": SPEECH_MODEL_ID},
    }


def _load_text_model():
    global _text_tokenizer, _text_model
    if _text_model is None:
        _require_dependencies()
        _text_tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
        _text_model = AutoModelForSequenceClassification.from_pretrained(TEXT_MODEL_ID)
        _text_model.eval()
    return _text_tokenizer, _text_model


def _load_speech_model():
    global _speech_feature_extractor, _speech_model
    if _speech_model is None:
        _require_dependencies()
        _speech_feature_extractor = AutoFeatureExtractor.from_pretrained(SPEECH_MODEL_ID)
        _speech_model = AutoModelForAudioClassification.from_pretrained(SPEECH_MODEL_ID)
        _speech_model.eval()
    return _speech_feature_extractor, _speech_model


def _scores_for(model, logits):
    probabilities = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    labels = model.config.id2label
    return {
        str(labels.get(index, labels.get(str(index), f"class_{index}"))).lower(): float(score)
        for index, score in enumerate(probabilities)
    }


def predict_text(text: str):
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Enter some text to analyze.")
    if len(cleaned) > 2000:
        raise ValueError("Text must be 2,000 characters or fewer.")
    with _model_lock:
        tokenizer, model = _load_text_model()
        inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            logits = model(**inputs).logits
        return {"scores": _scores_for(model, logits), "model": TEXT_MODEL_ID, "input_type": "text"}


def decode_wav_16khz(wav_bytes: bytes):
    """Read a mono/stereo PCM16 WAV and resample it to 16 kHz mono."""
    try:
        with wave.open(BytesIO(wav_bytes), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frame_count = wav.getnframes()
            if wav.getcomptype() != "NONE" or sample_width != 2:
                raise ValueError("Audio must be uncompressed 16-bit PCM WAV.")
            if channels not in (1, 2):
                raise ValueError("Audio must have one or two channels.")
            if sample_rate < 8000 or sample_rate > 96000:
                raise ValueError("Audio sample rate must be between 8 kHz and 96 kHz.")
            if frame_count < sample_rate // 2 or frame_count > sample_rate * 30:
                raise ValueError("Record or upload between 0.5 and 30 seconds of speech.")
            raw = wav.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Could not read this audio. Record speech or upload a supported audio file.") from exc

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1)
    if not np.any(np.abs(samples) > 0.005):
        raise ValueError("No speech audio was detected. Check your recording and try again.")

    output_length = max(1, round(len(samples) * 16000 / sample_rate))
    if sample_rate != 16000:
        old_positions = np.arange(len(samples), dtype=np.float64) / sample_rate
        new_positions = np.arange(output_length, dtype=np.float64) / 16000
        samples = np.interp(new_positions, old_positions, samples).astype(np.float32)
    return samples


def predict_speech(wav_bytes: bytes):
    samples = decode_wav_16khz(wav_bytes)
    with _model_lock:
        feature_extractor, model = _load_speech_model()
        inputs = feature_extractor(samples, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.inference_mode():
            logits = model(**inputs).logits
        return {"scores": _scores_for(model, logits), "model": SPEECH_MODEL_ID, "input_type": "speech"}
