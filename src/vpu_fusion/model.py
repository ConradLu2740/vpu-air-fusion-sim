from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .aec import apply_aec
from .config import SimConfig


class FusionNet(nn.Module):
    def __init__(self, in_channels: int = 2, hidden_channels: int = 16, mask_max: float = 1.0):
        super().__init__()
        if mask_max <= 0.05:
            raise ValueError("mask_max must be greater than 0.05")
        self.mask_max = float(mask_max)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.05 + (self.mask_max - 0.05) * self.net(x)


def _window(config: SimConfig) -> torch.Tensor:
    return torch.hann_window(config.frame_length)


def _input_gain(air: torch.Tensor, config: SimConfig) -> torch.Tensor:
    frame = max(1, int(0.02 * config.sample_rate))
    if air.shape[-1] >= frame:
        frames = air.unfold(-1, frame, frame)
        rms = torch.sqrt(torch.mean(frames**2, dim=-1) + 1e-12)
        level = torch.quantile(rms, 0.9)
    else:
        level = torch.sqrt(torch.mean(air**2, dim=-1) + 1e-12)
    target = max(config.speech_rms, 1e-8)
    return torch.clamp(level / target, min=1e-3, max=1e3)


def _stft_torch(x: torch.Tensor, config: SimConfig) -> torch.Tensor:
    return torch.stft(
        x,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.frame_length,
        window=_window(config).to(x.device),
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )


def _istft_torch(spectrum: torch.Tensor, config: SimConfig, length: int) -> torch.Tensor:
    return torch.istft(
        spectrum,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.frame_length,
        window=_window(config).to(spectrum.device),
        center=True,
        length=length,
    )


def _features(air: torch.Tensor, vpu: Optional[torch.Tensor]) -> torch.Tensor:
    air_mag = torch.log1p(torch.abs(air))
    if vpu is None:
        return air_mag.unsqueeze(1)
    vpu_mag = torch.log1p(torch.abs(vpu))
    return torch.stack([air_mag, vpu_mag], dim=1)


def _safety_blend(
    air: torch.Tensor,
    estimated: torch.Tensor,
    air_spectrum: torch.Tensor,
    vpu_spectrum: Optional[torch.Tensor] = None,
    gain: Optional[float] = 20.0,
) -> torch.Tensor:
    if gain is None:
        return estimated
    power = torch.abs(air_spectrum) ** 2
    if vpu_spectrum is not None:
        vpu_energy = torch.sqrt(torch.sum(torch.abs(vpu_spectrum) ** 2, dim=-2) + 1e-12)
        floor = torch.quantile(vpu_energy, 0.2, dim=-1, keepdim=True)
        peak = torch.quantile(vpu_energy, 0.95, dim=-1, keepdim=True)
        threshold = floor + 0.18 * torch.clamp(peak - floor, min=1e-8)
        width = 0.12 * torch.clamp(peak - floor, min=1e-8)
        speech_prob = torch.sigmoid((vpu_energy - threshold) / width)
        quiet = speech_prob < 0.25
    else:
        frame_energy = power.sum(dim=-2)
        quiet = frame_energy <= torch.quantile(frame_energy, 0.2, dim=-1, keepdim=True)
    masked = power.masked_fill(~quiet.unsqueeze(-2), 0.0)
    counts = quiet.sum(dim=-1).clamp_min(1).unsqueeze(-1)
    noise_power = masked.sum(dim=-1) / counts
    noise_fraction = noise_power.sum(dim=-1) / (power.mean(dim=-1).sum(dim=-1) + 1e-10)
    weight = torch.clamp(noise_fraction * gain, 0.0, 1.0).unsqueeze(-1)
    return air * (1.0 - weight) + estimated * weight


@torch.no_grad()
def apply_neural_fusion(
    air: np.ndarray,
    vpu: Optional[np.ndarray],
    model: FusionNet,
    config: SimConfig,
    device: Optional[torch.device] = None,
    safety_gain: Optional[float] = None,
    normalize_gain: bool = False,
) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    air_tensor = torch.from_numpy(np.asarray(air, dtype=np.float32)).unsqueeze(0).to(device)
    vpu_tensor = None
    if vpu is not None:
        vpu_tensor = torch.from_numpy(np.asarray(vpu, dtype=np.float32)).unsqueeze(0).to(device)
    input_gain = _input_gain(air_tensor, config) if normalize_gain else None
    if input_gain is not None:
        air_tensor = air_tensor / input_gain
        if vpu_tensor is not None:
            vpu_tensor = vpu_tensor / input_gain
    air_spectrum = _stft_torch(air_tensor, config)
    vpu_spectrum = _stft_torch(vpu_tensor, config) if vpu_tensor is not None else None
    features = _features(air_spectrum, vpu_spectrum)
    mask = model(features)
    estimated_spectrum = (air_spectrum.unsqueeze(1) * mask).squeeze(1)
    estimated = _istft_torch(estimated_spectrum, config, len(air))
    estimated = _safety_blend(air_tensor, estimated, air_spectrum, vpu_spectrum, gain=safety_gain)
    if input_gain is not None:
        estimated = estimated * input_gain
    return estimated.squeeze(0).cpu().numpy().astype(np.float64)


@torch.no_grad()
def apply_aec_neural_fusion(
    air: np.ndarray,
    vpu: np.ndarray,
    far_end: np.ndarray,
    model: FusionNet,
    config: SimConfig,
    device: Optional[torch.device] = None,
    safety_gain: Optional[float] = None,
    aec_options: Optional[Dict[str, object]] = None,
    normalize_gain: bool = False,
) -> Dict[str, object]:
    if len(air) != len(far_end) or len(vpu) != len(air):
        raise ValueError("air, vpu, and far_end must have the same length")
    aec_result = apply_aec(far_end, air, config.sample_rate, vpu=vpu, **(aec_options or {}))
    output = apply_neural_fusion(
        aec_result["output"], vpu, model, config,
        device=device, safety_gain=safety_gain,
        normalize_gain=normalize_gain,
    )
    return {"output": output, "aec": aec_result}


@torch.no_grad()
def apply_neural_fusion_streaming(
    air: np.ndarray,
    vpu: np.ndarray,
    model: FusionNet,
    config: SimConfig,
    device: Optional[torch.device] = None,
    chunk_ms: float = 20.0,
    lookahead_ms: float = 500.0,
    history_ms: float = 200.0,
    safety_gain: Optional[float] = None,
    normalize_gain: bool = False,
) -> np.ndarray:
    if chunk_ms <= 0 or lookahead_ms < chunk_ms or history_ms < 0:
        raise ValueError("require chunk_ms > 0, lookahead_ms >= chunk_ms, history_ms >= 0")
    chunk = max(1, int(config.sample_rate * chunk_ms / 1000.0))
    lookahead = max(0, int(config.sample_rate * lookahead_ms / 1000.0))
    history = min(len(air), max(0, int(config.sample_rate * history_ms / 1000.0)))
    output = np.zeros(len(air), dtype=np.float64)
    air_buffer = np.zeros(history, dtype=np.float64)
    vpu_buffer = np.zeros(history, dtype=np.float64)
    write_pos = 0
    for start in range(0, len(air), chunk):
        end = min(start + chunk, len(air))
        current = end - start
        air_buffer = np.concatenate([air_buffer, np.asarray(air[start:end], dtype=np.float64)])
        vpu_buffer = np.concatenate([vpu_buffer, np.asarray(vpu[start:end], dtype=np.float64)])
        if len(air_buffer) >= history + current + lookahead or end == len(air):
            target_length = history + current + lookahead
            if len(air_buffer) < target_length:
                pad = target_length - len(air_buffer)
                air_buffer = np.pad(air_buffer, (0, pad), mode="reflect")
                vpu_buffer = np.pad(vpu_buffer, (0, pad), mode="reflect")
            processed = apply_neural_fusion(
                air_buffer,
                vpu_buffer,
                model,
                config,
                device=device,
                safety_gain=safety_gain,
                normalize_gain=normalize_gain,
            )
            output[write_pos : write_pos + current] = processed[history : history + current]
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
        processed = apply_neural_fusion(
            air_buffer,
            vpu_buffer,
            model,
            config,
            device=device,
            safety_gain=safety_gain,
            normalize_gain=normalize_gain,
        )
        output[write_pos : write_pos + current] = processed[history : history + current]
        write_pos += current
        air_buffer = air_buffer[current:]
        vpu_buffer = vpu_buffer[current:]
    return output
