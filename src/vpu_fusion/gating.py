from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .architectures import apply_model_spectrum, apply_spectral_model_streaming
from .config import SimConfig, StreamingConfig
from .evaluate import si_snr
from .model import FusionNet, _features, _istft_torch, _stft_torch, apply_neural_fusion, apply_neural_fusion_streaming


def _apply_fusion_segment(
    air: np.ndarray,
    vpu: np.ndarray,
    model: nn.Module,
    architecture: Optional[str],
    config: SimConfig,
    device: torch.device,
) -> np.ndarray:
    if architecture in (None, "real_mask"):
        return apply_neural_fusion(air, vpu, model, config, device=device)
    air_tensor = torch.from_numpy(np.asarray(air, dtype=np.float32)).unsqueeze(0).to(device)
    vpu_tensor = torch.from_numpy(np.asarray(vpu, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        air_spectrum = _stft_torch(air_tensor, config)
        vpu_spectrum = _stft_torch(vpu_tensor, config)
        output = model(_features(air_spectrum, vpu_spectrum))
        estimated_spectrum = apply_model_spectrum(air_spectrum, output, architecture, config)
        estimated = _istft_torch(estimated_spectrum, config, len(air))
    return estimated.squeeze(0).cpu().numpy().astype(np.float64)


class GateNet(nn.Module):
    def __init__(self, in_features: int = 12, hidden_features: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, 3),
        )
        self.register_buffer("feature_mean", torch.zeros(in_features))
        self.register_buffer("feature_std", torch.ones(in_features))

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward_logits(self, features: torch.Tensor) -> torch.Tensor:
        normalized = (features - self.feature_mean) / self.feature_std.clamp_min(1e-6)
        return self.net(normalized)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(features), dim=-1)


def _rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value)) + 1e-12))


def _envelope(value: np.ndarray, frame: int = 80) -> np.ndarray:
    usable = len(value) // frame * frame
    if usable < frame:
        return np.asarray([_rms(value)], dtype=np.float64)
    return np.sqrt(np.mean(value[:usable].reshape(-1, frame) ** 2, axis=-1) + 1e-12)


def _flatness(value: np.ndarray) -> float:
    if len(value) < 16:
        return 0.0
    spectrum = np.abs(np.fft.rfft(value)) ** 2 + 1e-12
    return float(np.exp(np.mean(np.log(spectrum))) / np.mean(spectrum))


def _relative_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / (np.linalg.norm(right) + 1e-8))


def compute_gate_features(
    air: np.ndarray,
    vpu: np.ndarray,
    air_only: np.ndarray,
    fusion: np.ndarray,
    offset: int,
    length: int,
) -> np.ndarray:
    air_segment = air[offset:offset + length]
    vpu_segment = vpu[offset:offset + length]
    air_only_segment = air_only[offset:offset + length]
    fusion_segment = fusion[offset:offset + length]
    air_rms = _rms(air_segment)
    vpu_rms = _rms(vpu_segment)
    air_envelope = _envelope(air_segment)
    vpu_envelope = _envelope(vpu_segment)
    if len(air_envelope) > 1 and len(vpu_envelope) == len(air_envelope):
        correlation = float(np.corrcoef(air_envelope, vpu_envelope)[0, 1])
        if not np.isfinite(correlation):
            correlation = 0.0
    else:
        correlation = 0.0
    crest = float(np.max(np.abs(air_segment)) / max(air_rms, 1e-8))
    return np.asarray([
        np.log1p(air_rms * 100.0),
        np.log1p(vpu_rms * 100.0),
        np.clip(np.log((vpu_rms + 1e-8) / (air_rms + 1e-8)), -5.0, 5.0),
        correlation,
        _flatness(air_segment),
        _flatness(vpu_segment),
        _relative_difference(fusion_segment, air_only_segment),
        _relative_difference(fusion_segment, air_segment),
        _relative_difference(air_only_segment, air_segment),
        _rms(fusion_segment) / max(air_rms, 1e-8),
        _rms(air_only_segment) / max(air_rms, 1e-8),
        np.log1p(crest),
    ], dtype=np.float32)


def compute_gate_features_torch(
    air: torch.Tensor,
    vpu: torch.Tensor,
    air_only: torch.Tensor,
    fusion: torch.Tensor,
    offset: int,
    length: int,
) -> torch.Tensor:
    air_segment = air[..., offset:offset + length]
    vpu_segment = vpu[..., offset:offset + length]
    air_only_segment = air_only[..., offset:offset + length]
    fusion_segment = fusion[..., offset:offset + length]
    air_rms = torch.sqrt(torch.mean(air_segment ** 2, dim=-1) + 1e-12)
    vpu_rms = torch.sqrt(torch.mean(vpu_segment ** 2, dim=-1) + 1e-12)
    frame = max(1, min(80, length // 4))
    usable = length // frame * frame
    if usable >= frame:
        air_envelope = torch.sqrt(torch.mean(air_segment[..., :usable].reshape(*air_segment.shape[:-1], -1, frame) ** 2, dim=-1) + 1e-12)
        vpu_envelope = torch.sqrt(torch.mean(vpu_segment[..., :usable].reshape(*vpu_segment.shape[:-1], -1, frame) ** 2, dim=-1) + 1e-12)
        air_centered = air_envelope - air_envelope.mean(dim=-1, keepdim=True)
        vpu_centered = vpu_envelope - vpu_envelope.mean(dim=-1, keepdim=True)
        denominator = torch.sqrt(torch.sum(air_centered ** 2, dim=-1) * torch.sum(vpu_centered ** 2, dim=-1))
        correlation = torch.sum(air_centered * vpu_centered, dim=-1) / denominator.clamp_min(1e-8)
        correlation = torch.nan_to_num(correlation)
    else:
        correlation = torch.zeros_like(air_rms)
    air_spectrum = torch.abs(torch.fft.rfft(air_segment, dim=-1)) ** 2 + 1e-12
    vpu_spectrum = torch.abs(torch.fft.rfft(vpu_segment, dim=-1)) ** 2 + 1e-12
    air_flatness = torch.exp(torch.mean(torch.log(air_spectrum), dim=-1)) / torch.mean(air_spectrum, dim=-1)
    vpu_flatness = torch.exp(torch.mean(torch.log(vpu_spectrum), dim=-1)) / torch.mean(vpu_spectrum, dim=-1)
    fusion_rms = torch.sqrt(torch.mean(fusion_segment ** 2, dim=-1) + 1e-12)
    air_only_rms = torch.sqrt(torch.mean(air_only_segment ** 2, dim=-1) + 1e-12)
    crest = torch.max(torch.abs(air_segment), dim=-1).values / air_rms.clamp_min(1e-8)
    return torch.stack([
        torch.log1p(air_rms * 100.0),
        torch.log1p(vpu_rms * 100.0),
        torch.clamp(torch.log((vpu_rms + 1e-8) / (air_rms + 1e-8)), -5.0, 5.0),
        correlation,
        air_flatness,
        vpu_flatness,
        torch.linalg.norm(fusion_segment - air_only_segment, dim=-1) / torch.linalg.norm(air_only_segment, dim=-1).clamp_min(1e-8),
        torch.linalg.norm(fusion_segment - air_segment, dim=-1) / torch.linalg.norm(air_segment, dim=-1).clamp_min(1e-8),
        torch.linalg.norm(air_only_segment - air_segment, dim=-1) / torch.linalg.norm(air_segment, dim=-1).clamp_min(1e-8),
        fusion_rms / air_rms.clamp_min(1e-8),
        air_only_rms / air_rms.clamp_min(1e-8),
        torch.log1p(crest),
    ], dim=-1)


class GateExampleDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, object]],
        fusion_model: nn.Module,
        air_only_model: FusionNet,
        config: SimConfig,
        streaming: StreamingConfig,
        device: torch.device,
        target_ms: float = 100.0,
        fusion_architecture: Optional[str] = None,
    ):
        self.features: List[np.ndarray] = []
        self.labels: List[int] = []
        self.sample_names: List[str] = []
        target = max(1, int(config.sample_rate * target_ms / 1000.0))
        for sample in samples:
            air = np.asarray(sample["air"], dtype=np.float64)
            vpu = np.asarray(sample["vpu"], dtype=np.float64)
            clean = np.asarray(sample["clean"], dtype=np.float64)
            air_only = apply_neural_fusion(air, None, air_only_model, config, device=device)
            if fusion_architecture in (None, "real_mask"):
                fusion = apply_neural_fusion_streaming(
                    air, vpu, fusion_model, config, device=device,
                    chunk_ms=streaming.chunk_ms,
                    lookahead_ms=streaming.lookahead_ms,
                    history_ms=streaming.history_ms,
                )
            else:
                fusion = apply_spectral_model_streaming(
                    air, vpu, fusion_model, fusion_architecture, config, streaming, device=device,
                )
            for start in range(0, len(air) - target + 1, target):
                features = compute_gate_features(air, vpu, air_only, fusion, start, target)
                scores = np.asarray([
                    si_snr(clean[start:start + target], air[start:start + target]),
                    si_snr(clean[start:start + target], air_only[start:start + target]),
                    si_snr(clean[start:start + target], fusion[start:start + target]),
                ])
                self.features.append(features)
                self.labels.append(int(np.argmax(scores)))
                self.sample_names.append(str(sample.get("name", "")))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "features": torch.from_numpy(self.features[index]),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
        }


class GatedWindowDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, object]],
        config: SimConfig,
        streaming: StreamingConfig,
        seed: int = 0,
        history_ms: float = 200.0,
        target_ms: float = 100.0,
    ):
        self.samples = samples
        self.config = config
        self.streaming = streaming
        self.rng = np.random.default_rng(seed)
        self.history = max(0, int(config.sample_rate * history_ms / 1000.0))
        self.target = max(1, int(config.sample_rate * target_ms / 1000.0))

    def __len__(self) -> int:
        return len(self.samples)

    def _slice(self, array: np.ndarray, start: int, length: int) -> np.ndarray:
        segment = array[start:start + length]
        if len(segment) < length:
            segment = np.pad(segment, (0, length - len(segment)), mode="reflect")
        return segment

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        air = np.asarray(sample["air"], dtype=np.float32)
        vpu = np.asarray(sample["vpu"], dtype=np.float32)
        clean = np.asarray(sample["clean"], dtype=np.float32)
        minimum_start = min(self.history, max(0, len(air) - self.target))
        maximum_start = max(minimum_start, len(air) - self.target)
        target_start = int(self.rng.integers(minimum_start, maximum_start + 1))
        window_start = max(0, target_start - self.history)
        window_length = self.history + self.target
        air_window = self._slice(air, window_start, window_length)
        vpu_window = self._slice(vpu, window_start, window_length)
        clean_window = self._slice(clean, window_start, window_length)
        snr_db = float(sample.get("snr_db", 0.0))
        dropout_probability = 0.5 if snr_db >= 15.0 else 0.25
        if self.rng.random() < dropout_probability:
            if self.rng.random() < 0.7:
                vpu_window = np.zeros_like(vpu_window)
            else:
                vpu_window = vpu_window + self.rng.standard_normal(vpu_window.shape).astype(np.float32) * float(np.std(vpu_window))
        offset = target_start - window_start
        return {
            "air": torch.from_numpy(air_window),
            "vpu": torch.from_numpy(vpu_window),
            "clean": torch.from_numpy(clean_window),
            "target_start": torch.tensor(offset, dtype=torch.long),
            "target_length": torch.tensor(self.target, dtype=torch.long),
            "snr_db": torch.tensor(snr_db, dtype=torch.float32),
        }


class GatedFusionModel(nn.Module):
    def __init__(self, fusion_model: FusionNet, air_only_model: FusionNet, gate: GateNet, config: SimConfig):
        super().__init__()
        self.fusion_model = fusion_model
        self.air_only_model = air_only_model
        self.gate = gate
        self.config = config

    def forward(self, air: torch.Tensor, vpu: torch.Tensor, target_start: torch.Tensor, target_length: torch.Tensor) -> Dict[str, torch.Tensor]:
        from .model import _features, _istft_torch, _stft_torch

        air_spectrum = _stft_torch(air, self.config)
        vpu_spectrum = _stft_torch(vpu, self.config)
        fusion_mask = self.fusion_model(_features(air_spectrum, vpu_spectrum))
        air_only_mask = self.air_only_model(_features(air_spectrum, None))
        fusion = _istft_torch((air_spectrum.unsqueeze(1) * fusion_mask).squeeze(1), self.config, air.shape[-1])
        air_only = _istft_torch((air_spectrum.unsqueeze(1) * air_only_mask).squeeze(1), self.config, air.shape[-1])
        start = int(target_start[0].item())
        length = int(target_length[0].item())
        features = compute_gate_features_torch(air, vpu, air_only, fusion, start, length)
        weights = self.gate(features)
        raw = air[..., start:start + length]
        output = weights[:, 0:1] * raw + weights[:, 1:2] * air_only[..., start:start + length] + weights[:, 2:3] * fusion[..., start:start + length]
        return {
            "output": output,
            "weights": weights,
            "raw": raw,
            "air_only": air_only[..., start:start + length],
            "fusion": fusion[..., start:start + length],
        }


def apply_gated_fusion_streaming(
    air: np.ndarray,
    vpu: np.ndarray,
    fusion_model: nn.Module,
    air_only_model: FusionNet,
    gate: GateNet,
    config: SimConfig,
    streaming: StreamingConfig,
    device: Optional[torch.device] = None,
    smooth_blocks: int = 5,
    fusion_architecture: Optional[str] = None,
    fusion_floor: float = 0.0,
    gate_temperature: float = 1.0,
) -> np.ndarray:
    if not 0.0 <= fusion_floor <= 1.0:
        raise ValueError("fusion_floor must be between 0 and 1")
    if gate_temperature <= 0.0:
        raise ValueError("gate_temperature must be positive")
    device = device or next(fusion_model.parameters()).device
    fusion_model.eval()
    air_only_model.eval()
    gate.eval()
    chunk = max(1, int(config.sample_rate * streaming.chunk_ms / 1000.0))
    lookahead = max(0, int(config.sample_rate * streaming.lookahead_ms / 1000.0))
    history = min(len(air), max(0, int(config.sample_rate * streaming.history_ms / 1000.0)))
    output = np.zeros(len(air), dtype=np.float64)
    air_buffer = np.zeros(history, dtype=np.float64)
    vpu_buffer = np.zeros(history, dtype=np.float64)
    write_pos = 0
    weight_history: Deque[np.ndarray] = deque(maxlen=max(1, smooth_blocks))

    def process(segment_air: np.ndarray, segment_vpu: np.ndarray, current_air: np.ndarray, current_vpu: np.ndarray) -> np.ndarray:
        fusion = _apply_fusion_segment(segment_air, segment_vpu, fusion_model, fusion_architecture, config, device)
        air_only = apply_neural_fusion(segment_air, None, air_only_model, config, device=device)
        target_length = len(segment_air) - history
        features = compute_gate_features(segment_air, segment_vpu, air_only, fusion, history, target_length)
        with torch.no_grad():
            logits = gate.forward_logits(torch.from_numpy(features).unsqueeze(0).to(device))
            weights = torch.softmax(logits / gate_temperature, dim=-1)
            if fusion_floor > 0.0:
                fusion_weight = weights[:, 2].clamp_min(fusion_floor)
                other = weights[:, :2]
                other = other / other.sum(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 - fusion_weight.unsqueeze(-1))
                weights = torch.cat((other, fusion_weight.unsqueeze(-1)), dim=-1)
            weights = weights.squeeze(0).cpu().numpy()
        weight_history.append(weights)
        smoothed = np.mean(weight_history, axis=0)
        start = history
        raw = segment_air[start:start + len(current_air)]
        enhanced = (
            smoothed[0] * raw
            + smoothed[1] * air_only[start:start + len(current_air)]
            + smoothed[2] * fusion[start:start + len(current_air)]
        )
        return enhanced

    for start in range(0, len(air), chunk):
        end = min(start + chunk, len(air))
        current = end - start
        air_buffer = np.concatenate((air_buffer, np.asarray(air[start:end], dtype=np.float64)))
        vpu_buffer = np.concatenate((vpu_buffer, np.asarray(vpu[start:end], dtype=np.float64)))
        if len(air_buffer) >= history + current + lookahead or end == len(air):
            target_length = history + current + lookahead
            if len(air_buffer) < target_length:
                pad = target_length - len(air_buffer)
                air_buffer = np.pad(air_buffer, (0, pad), mode="reflect")
                vpu_buffer = np.pad(vpu_buffer, (0, pad), mode="reflect")
            enhanced = process(air_buffer, vpu_buffer, air_buffer[history:history + current], vpu_buffer[history:history + current])
            output[write_pos:write_pos + current] = enhanced
            write_pos += current
            air_buffer = air_buffer[current:]
            vpu_buffer = vpu_buffer[current:]
    while write_pos < len(air):
        current = min(chunk, len(air) - write_pos)
        target_length = history + current + lookahead
        if len(air_buffer) < target_length:
            pad = target_length - len(air_buffer)
            air_buffer = np.pad(air_buffer, (0, pad), mode="reflect")
            vpu_buffer = np.pad(vpu_buffer, (0, pad), mode="reflect")
        enhanced = process(air_buffer, vpu_buffer, air_buffer[history:history + current], vpu_buffer[history:history + current])
        output[write_pos:write_pos + current] = enhanced
        write_pos += current
        air_buffer = air_buffer[current:]
        vpu_buffer = vpu_buffer[current:]
    return output
