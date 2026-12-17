from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .config import SimConfig, StreamingConfig
from .model import FusionNet, _features, _istft_torch, _stft_torch


class ComplexMaskNet(nn.Module):
    def __init__(self, in_channels: int = 2, hidden_channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 2, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(features))


class DeepFilterLiteNet(nn.Module):
    def __init__(self, in_channels: int = 2, hidden_channels: int = 12, taps: int = 3, max_frequency_hz: float = 4000.0):
        super().__init__()
        if taps < 1 or taps % 2 != 1:
            raise ValueError("taps must be a positive odd number")
        self.taps = taps
        self.max_frequency_hz = max_frequency_hz
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.gain_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.filter_head = nn.Conv2d(hidden_channels, 2 * taps, kernel_size=1)
        nn.init.zeros_(self.filter_head.bias)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.net(features)
        gain = 0.05 + 0.95 * torch.sigmoid(self.gain_head(hidden))
        coefficients = torch.tanh(self.filter_head(hidden))
        return {"gain": gain, "coefficients": coefficients, "max_frequency_hz": self.max_frequency_hz}


def apply_model_spectrum(
    air_spectrum: torch.Tensor,
    output: Dict[str, object] | torch.Tensor,
    architecture: str,
    config: SimConfig,
) -> torch.Tensor:
    if architecture == "complex_mask":
        mask = torch.complex(output[:, 0], output[:, 1])
        return air_spectrum * mask
    if architecture != "deep_filter_lite":
        raise ValueError(f"unknown architecture: {architecture}")
    gain = output["gain"].squeeze(1)
    coefficients = output["coefficients"]
    batch, _, frames = air_spectrum.shape
    taps = coefficients.shape[1] // 2
    coefficients = coefficients.reshape(batch, 2, taps, *air_spectrum.shape[1:])
    half = taps // 2
    if half:
        padded = torch.cat([
            air_spectrum[:, :, :1].repeat(1, 1, half),
            air_spectrum,
            air_spectrum[:, :, -1:].repeat(1, 1, half),
        ], dim=-1)
    else:
        padded = air_spectrum
    filtered = torch.zeros_like(air_spectrum)
    for tap in range(taps):
        coefficient = torch.complex(coefficients[:, 0, tap], coefficients[:, 1, tap])
        shifted = padded[:, :, tap:tap + frames]
        filtered = filtered + coefficient * shifted
    frequencies = torch.fft.rfftfreq(config.n_fft, d=1.0 / config.sample_rate, device=air_spectrum.device)
    low_frequency = (frequencies <= output.get("max_frequency_hz", 4000.0)).to(air_spectrum.dtype)
    enhanced = air_spectrum * gain
    return enhanced + filtered * low_frequency[None, :, None]


def apply_spectral_model_streaming(
    air: np.ndarray,
    vpu: np.ndarray,
    model: nn.Module,
    architecture: str,
    config: SimConfig,
    streaming: StreamingConfig,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    chunk = max(1, int(config.sample_rate * streaming.chunk_ms / 1000.0))
    lookahead = max(0, int(config.sample_rate * streaming.lookahead_ms / 1000.0))
    history = min(len(air), max(0, int(config.sample_rate * streaming.history_ms / 1000.0)))
    output = np.zeros(len(air), dtype=np.float64)
    air_buffer = np.zeros(history, dtype=np.float64)
    vpu_buffer = np.zeros(history, dtype=np.float64)
    write_pos = 0

    def process(segment_air: np.ndarray, segment_vpu: np.ndarray, current: int) -> np.ndarray:
        air_tensor = torch.from_numpy(segment_air.astype(np.float32)).unsqueeze(0).to(device)
        vpu_tensor = torch.from_numpy(segment_vpu.astype(np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            air_spectrum = _stft_torch(air_tensor, config)
            vpu_spectrum = _stft_torch(vpu_tensor, config)
            model_output = model(_features(air_spectrum, vpu_spectrum))
            estimated_spectrum = apply_model_spectrum(air_spectrum, model_output, architecture, config)
            estimated = _istft_torch(estimated_spectrum, config, len(segment_air))
        return estimated[0, history:history + current].cpu().numpy().astype(np.float64)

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
            output[write_pos:write_pos + current] = process(air_buffer, vpu_buffer, current)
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
        output[write_pos:write_pos + current] = process(air_buffer, vpu_buffer, current)
        write_pos += current
        air_buffer = air_buffer[current:]
        vpu_buffer = vpu_buffer[current:]
    return output
