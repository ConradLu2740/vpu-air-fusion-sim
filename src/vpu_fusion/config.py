from dataclasses import dataclass
from typing import Tuple


@dataclass
class SimConfig:
    sample_rate: int = 16000
    duration: float = 10.0
    frame_length: int = 320
    hop_length: int = 160
    n_fft: int = 512
    seed: int = 42
    snr_levels: Tuple[float, ...] = (0.0, 10.0, 20.0)
    noise_types: Tuple[str, ...] = ("wind", "traffic", "chatter")
    speech_rms: float = 0.08
    vpu_noise_attenuation_db: float = 12.0
    gain_augmentation_db: float = 12.0
    spectral_loss_weight: float = 0.2
    high_snr_threshold_db: float = 15.0
    high_snr_loss_weight: float = 2.0
    regression_loss_weight: float = 0.5
    vpu_dropout_prob: float = 0.25
    air_only_consistency_weight: float = 0.2
    mask_max: float = 1.0


@dataclass
class StreamingConfig:
    chunk_ms: float = 20.0
    history_ms: float = 200.0
    lookahead_ms: float = 80.0
