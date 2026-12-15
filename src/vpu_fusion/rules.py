from typing import Dict, Tuple

import librosa
import numpy as np
from scipy import ndimage

from .config import SimConfig


def _stft(x: np.ndarray, config: SimConfig) -> np.ndarray:
    return librosa.stft(
        np.asarray(x, dtype=np.float32),
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.frame_length,
        center=True,
        pad_mode="reflect",
    )


def _istft(spectrum: np.ndarray, config: SimConfig, length: int) -> np.ndarray:
    x = librosa.istft(
        spectrum,
        hop_length=config.hop_length,
        win_length=config.frame_length,
        n_fft=config.n_fft,
        center=True,
        length=length,
    )
    return np.asarray(x, dtype=np.float64)


def _smooth(x: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter1d(x, size=size, axis=-1, mode="nearest")


def _noise_estimate(power: np.ndarray, speech_prob: np.ndarray) -> np.ndarray:
    quiet = speech_prob < 0.25
    if np.count_nonzero(quiet) >= 3:
        return np.percentile(power[:, quiet], 20, axis=1)
    return np.percentile(power, 15, axis=1)


def _wiener_gain(power: np.ndarray, noise_power: np.ndarray) -> np.ndarray:
    gain = (power - 1.6 * noise_power[:, None]) / (power + 1e-10)
    return np.clip(gain, 0.06, 1.0)


def denoise_air_only(air: np.ndarray, config: SimConfig) -> np.ndarray:
    spectrum = _stft(air, config)
    power = np.abs(spectrum) ** 2
    frame_energy = np.sum(power, axis=0)
    quiet = frame_energy <= np.percentile(frame_energy, 20)
    noise_power = np.percentile(power[:, quiet], 35, axis=1)
    gain = _wiener_gain(power, noise_power)
    gain = ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")
    return _istft(spectrum * gain, config, len(air))


def rule_fusion(air: np.ndarray, vpu: np.ndarray, config: SimConfig) -> Tuple[np.ndarray, Dict[str, float]]:
    air_spectrum = _stft(air, config)
    vpu_spectrum = _stft(vpu, config)
    air_power = np.abs(air_spectrum) ** 2
    vpu_power = np.abs(vpu_spectrum) ** 2

    vpu_energy = np.sqrt(np.sum(vpu_power, axis=0) + 1e-12)
    floor = float(np.percentile(vpu_energy, 20))
    peak = float(np.percentile(vpu_energy, 95))
    threshold = floor + 0.18 * max(peak - floor, 1e-8)
    width = 0.12 * max(peak - floor, 1e-8)
    speech_prob = 1.0 / (1.0 + np.exp(-(vpu_energy - threshold) / max(width, 1e-8)))
    speech_prob = _smooth(speech_prob, 5)

    noise_power = _noise_estimate(air_power, speech_prob)
    gain = _wiener_gain(air_power, noise_power)

    frequencies = librosa.fft_frequencies(sr=config.sample_rate, n_fft=config.n_fft)
    low = frequencies < 500
    air_low_fraction = float(np.sum(air_power[low]) / (np.sum(air_power) + 1e-12))
    vpu_low_fraction = float(np.sum(vpu_power[low]) / (np.sum(vpu_power) + 1e-12))
    noise_fraction = float(np.sum(noise_power) / (np.sum(np.mean(air_power, axis=1)) + 1e-12))
    wind_score = float(np.clip((air_low_fraction - 0.55) / 0.30, 0.0, 1.0))
    wind_score *= float(np.clip(noise_fraction * 20.0, 0.0, 1.0))
    if np.any(low):
        gain[low] *= 1.0 - 0.65 * wind_score

    gate_strength = float(np.clip(noise_fraction * 4.0, 0.0, 1.0))
    gain *= 1.0 - gate_strength * 0.75 * (1.0 - speech_prob[None, :])
    gain = ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")
    gain = np.clip(gain, 0.03, 1.0)
    output = _istft(air_spectrum * gain, config, len(air))

    info = {
        "speech_prob": float(np.mean(speech_prob)),
        "wind_score": wind_score,
        "air_low_fraction": air_low_fraction,
        "vpu_low_fraction": vpu_low_fraction,
        "noise_fraction": noise_fraction,
        "mean_gain": float(np.mean(gain)),
    }
    return output, info
