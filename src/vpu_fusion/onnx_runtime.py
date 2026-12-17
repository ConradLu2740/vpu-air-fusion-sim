from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from .config import SimConfig


def _safety_blend(
    air: np.ndarray,
    estimated: np.ndarray,
    air_spectrum: np.ndarray,
    vpu_spectrum: np.ndarray,
    gain: Optional[float],
) -> np.ndarray:
    if gain is None:
        return estimated
    power = np.abs(air_spectrum) ** 2
    vpu_energy = np.sqrt(np.sum(np.abs(vpu_spectrum) ** 2, axis=-2) + 1e-12)
    floor = np.quantile(vpu_energy, 0.2, axis=-1, keepdims=True)
    peak = np.quantile(vpu_energy, 0.95, axis=-1, keepdims=True)
    threshold = floor + 0.18 * np.clip(peak - floor, min=1e-8)
    width = 0.12 * np.clip(peak - floor, min=1e-8)
    speech_prob = 1.0 / (1.0 + np.exp(-(vpu_energy - threshold) / width))
    quiet = speech_prob < 0.25
    masked = np.where(quiet[..., None], power, 0.0)
    counts = np.maximum(quiet.sum(axis=-1), 1)[..., None]
    noise_power = masked.sum(axis=-2) / counts
    noise_fraction = noise_power.sum(axis=-1) / (power.mean(axis=-1).sum(axis=-1) + 1e-10)
    weight = np.clip(noise_fraction * gain, 0.0, 1.0)[..., None]
    return air * (1.0 - weight) + estimated * weight


def _input_gain(air: np.ndarray, config: SimConfig) -> float:
    frame = max(1, int(0.02 * config.sample_rate))
    if len(air) >= frame:
        frames = air[:len(air) // frame * frame].reshape(-1, frame)
        rms = np.sqrt(np.mean(frames**2, axis=-1) + 1e-12)
        level = float(np.quantile(rms, 0.9))
    else:
        level = float(np.sqrt(np.mean(air**2) + 1e-12))
    target = max(config.speech_rms, 1e-8)
    return float(np.clip(level / target, 1e-3, 1e3))


class OnnxFusion:
    def __init__(self, model_path: Path, config: SimConfig, safety_gain: Optional[float] = None, normalize_gain: bool = False):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("install ONNX support with: python -m pip install -e '.[onnx]'") from error
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.config = config
        self.safety_gain = safety_gain
        self.normalize_gain = normalize_gain

    def __call__(self, air: np.ndarray, vpu: np.ndarray) -> np.ndarray:
        air = np.asarray(air, dtype=np.float32)
        vpu = np.asarray(vpu, dtype=np.float32)
        if air.ndim != 1 or vpu.ndim != 1 or len(air) != len(vpu):
            raise ValueError("air and vpu must be aligned one-dimensional signals")
        input_gain = _input_gain(air, self.config) if self.normalize_gain else None
        if input_gain is not None:
            air = air / input_gain
            vpu = vpu / input_gain
        air_spectrum = librosa.stft(
            air, n_fft=self.config.n_fft, hop_length=self.config.hop_length,
            win_length=self.config.frame_length, center=True, pad_mode="reflect",
        )
        vpu_spectrum = librosa.stft(
            vpu, n_fft=self.config.n_fft, hop_length=self.config.hop_length,
            win_length=self.config.frame_length, center=True, pad_mode="reflect",
        )
        features = np.stack(
            (np.log1p(np.abs(air_spectrum)), np.log1p(np.abs(vpu_spectrum))), axis=0,
        )[None, ...].astype(np.float32)
        mask = self.session.run(None, {"features": features})[0]
        estimated_spectrum = air_spectrum[None, ...] * mask
        estimated = librosa.istft(
            estimated_spectrum[0], hop_length=self.config.hop_length,
            win_length=self.config.frame_length, length=len(air),
        )
        estimated = np.asarray(estimated).reshape(-1)
        estimated = _safety_blend(air, estimated, air_spectrum, vpu_spectrum, self.safety_gain)
        if input_gain is not None:
            estimated = estimated * input_gain
        return estimated
