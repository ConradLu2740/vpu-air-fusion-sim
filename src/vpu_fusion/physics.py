from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal


@dataclass
class PhysicsParams:
    wind_speed: float
    rt60: float
    drr: float
    bone_cutoff: float
    bone_delay_ms: float
    bone_coupling: float
    mic_distance: float
    ear_gain_db: float
    vpu_contact: float


def sample_physics_params(rng: np.random.Generator) -> PhysicsParams:
    return PhysicsParams(
        wind_speed=float(rng.uniform(0.0, 15.0)),
        rt60=float(rng.uniform(0.2, 0.8)),
        drr=float(rng.uniform(0.3, 0.8)),
        bone_cutoff=float(rng.uniform(1500.0, 3000.0)),
        bone_delay_ms=float(rng.uniform(0.5, 3.0)),
        bone_coupling=float(rng.uniform(0.6, 1.2)),
        mic_distance=float(rng.uniform(0.1, 0.5)),
        ear_gain_db=float(rng.uniform(-6.0, 6.0)),
        vpu_contact=float(rng.uniform(0.4, 1.0)),
    )


def room_impulse_response(sr: int, params: PhysicsParams, rng: np.random.Generator) -> np.ndarray:
    length = max(1, int((params.rt60 + 0.1) * sr))
    t = np.arange(length) / sr
    reverb = rng.standard_normal(length)
    reverb = signal.sosfilt(signal.butter(2, 6000, btype="lowpass", fs=sr, output="sos"), reverb)
    reverb *= np.exp(-6.9078 * t / params.rt60)
    reverb[0] = 0.0
    reverb *= np.sqrt(params.drr) / (np.sqrt(np.sum(reverb**2)) + 1e-12)
    impulse = reverb
    impulse[0] += 1.0
    return impulse / (np.sqrt(np.sum(impulse**2)) + 1e-12)


def air_path(clean: np.ndarray, sr: int, params: PhysicsParams, rng: np.random.Generator) -> np.ndarray:
    impulse = room_impulse_response(sr, params, rng)
    propagated = signal.fftconvolve(clean, impulse, mode="full")[: len(clean)]
    cutoff = min(7000.0 / (0.5 + params.mic_distance), 0.95 * sr / 2)
    propagated = signal.sosfilt(signal.butter(2, cutoff, btype="lowpass", fs=sr, output="sos"), propagated)
    return propagated * (0.25 / max(params.mic_distance, 0.05)) * 10 ** (params.ear_gain_db / 20.0)


def bone_path(
    clean: np.ndarray,
    sr: int,
    params: PhysicsParams,
    rng: np.random.Generator,
    add_mechanical: bool = True,
) -> np.ndarray:
    n = len(clean)
    sos = signal.butter(2, params.bone_cutoff, btype="lowpass", fs=sr, output="sos")
    coupling = params.bone_coupling * params.vpu_contact
    bone = signal.sosfilt(sos, clean) * coupling
    delay = int(round(params.bone_delay_ms * sr / 1000.0))
    bone = np.pad(bone, (delay, 0))[:n]
    if not add_mechanical:
        return bone
    mechanical = signal.sosfilt(
        signal.butter(3, [120, 1800], btype="bandpass", fs=sr, output="sos"),
        rng.standard_normal(n),
    )
    mechanical /= np.sqrt(np.mean(mechanical**2) + 1e-12)
    impulse_count = max(1, n // max(1, int(2 * sr)))
    for _ in range(impulse_count):
        start = int(rng.integers(0, max(1, n - int(0.03 * sr))))
        width = min(int(0.03 * sr), n - start)
        burst = rng.standard_normal(width) * np.exp(-np.arange(width) / max(1, int(0.004 * sr)))
        mechanical[start : start + width] += burst
    bone_rms = np.sqrt(np.mean(bone**2) + 1e-12)
    mechanical_level = 0.02 + 0.04 * (1.0 - params.vpu_contact)
    return bone + mechanical * bone_rms * mechanical_level


def _slow_envelope(length: int, rng: np.random.Generator, points: int = 12) -> np.ndarray:
    anchors = rng.uniform(0.35, 1.0, points)
    positions = np.linspace(0, length - 1, points)
    return np.interp(np.arange(length), positions, anchors)


def wind_noise(length: int, sr: int, params: PhysicsParams, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length)
    cutoff = 40.0 + 12.0 * params.wind_speed
    colored = signal.sosfilt(signal.butter(3, cutoff, btype="lowpass", fs=sr, output="sos"), white)
    dynamic_pressure = 0.5 * 1.225 * params.wind_speed**2
    scale = dynamic_pressure / (0.5 * 1.225 * 15.0**2)
    envelope = _slow_envelope(length, rng)
    wind = colored * envelope * scale
    return 1.5 * np.tanh(wind / 1.5)


def traffic_noise(length: int, sr: int, params: PhysicsParams, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length)
    low = signal.sosfilt(signal.butter(4, 220, btype="lowpass", fs=sr, output="sos"), white)
    mid = signal.sosfilt(
        signal.butter(3, [250, 1100], btype="bandpass", fs=sr, output="sos"),
        rng.standard_normal(length),
    )
    envelope = _slow_envelope(length, rng, points=9)
    x = (low * 1.8 + mid * 0.25) * envelope
    return x / (np.std(x) + 1e-8)


def _voiced_source(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length) / sr
    f0 = rng.uniform(85.0, 190.0)
    source = np.zeros(length)
    for harmonic in range(1, 14):
        source += np.sin(2 * np.pi * f0 * harmonic * t + rng.uniform(0, 2 * np.pi)) / harmonic
    formants = (
        (rng.uniform(500.0, 800.0), rng.uniform(4.0, 7.0)),
        (rng.uniform(1000.0, 1500.0), rng.uniform(6.0, 9.0)),
        (rng.uniform(2200.0, 2900.0), rng.uniform(8.0, 11.0)),
    )
    for formant, q in formants:
        b, a = signal.iirpeak(formant, q, fs=sr)
        source = signal.lfilter(b, a, source)
    return source


def chatter_noise(length: int, sr: int, params: PhysicsParams, rng: np.random.Generator) -> np.ndarray:
    source_count = int(rng.integers(2, 4))
    source = np.zeros(length)
    for _ in range(source_count):
        source += _voiced_source(length, sr, rng) * rng.uniform(0.5, 1.0)
    envelope = np.zeros(length)
    cursor = 0
    while cursor < length:
        syllable = min(int(rng.uniform(0.16, 0.38) * sr), length - cursor)
        envelope[cursor : cursor + syllable] = np.sin(np.linspace(0, np.pi, syllable)) ** 1.2
        cursor += syllable + int(rng.uniform(0.04, 0.14) * sr)
    x = source * envelope
    return x / (np.std(x) + 1e-8)


def apply_global_snr(reference: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    reference_rms = np.sqrt(np.mean(np.square(reference)) + 1e-12)
    noise_rms = np.sqrt(np.mean(np.square(noise)) + 1e-12)
    return noise * (reference_rms / (noise_rms * 10 ** (snr_db / 20)))


def echo_path(far_end: np.ndarray, sr: int, delay_ms: float = 80.0, decay: float = 0.35) -> np.ndarray:
    delay = max(1, int(sr * delay_ms / 1000.0))
    echo = np.zeros(len(far_end))
    for tap in range(1, 4):
        offset = delay * tap
        if offset >= len(far_end):
            break
        echo[offset:] += far_end[: len(far_end) - offset] * decay**tap
    return echo


def apply_bluetooth_channel(
    audio: np.ndarray,
    sr: int,
    delay_ms: float = 20.0,
    packet_loss: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    packet_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    if not 0 <= packet_loss < 1:
        raise ValueError("packet_loss must be in [0, 1)")
    rng = rng or np.random.default_rng(0)
    frame = max(1, int(0.02 * sr))
    padding = (-len(audio)) % frame
    padded = np.pad(audio, (0, padding))
    packets = padded.reshape(-1, frame)
    keep = rng.random(len(packets)) >= packet_loss if packet_mask is None else np.asarray(packet_mask, dtype=bool)
    if keep.shape[0] != len(packets):
        raise ValueError("packet_mask length does not match audio packets")
    packets = packets * keep[:, None]
    delayed = np.pad(packets.reshape(-1), (int(sr * delay_ms / 1000.0), 0))
    return delayed[: len(audio)]
