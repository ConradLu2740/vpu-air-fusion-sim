from typing import Dict, Optional, Union

import numpy as np
from scipy.signal import correlate


def _as_1d(signal: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional signal")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def estimate_delay(
    far_end: np.ndarray,
    near_end: np.ndarray,
    sample_rate: int,
    max_delay_ms: float = 200.0,
    analysis_ms: float = 1500.0,
) -> int:
    far = _as_1d(far_end, "far_end")
    near = _as_1d(near_end, "near_end")
    if sample_rate <= 0 or max_delay_ms < 0 or analysis_ms <= 0:
        raise ValueError("invalid delay estimation parameters")
    count = min(len(far), len(near), int(sample_rate * analysis_ms / 1000))
    if count < 32:
        return 0
    correlation = correlate(near[:count], far[:count], mode="full", method="fft")
    lags = np.arange(-(count - 1), count)
    max_lag = min(int(sample_rate * max_delay_ms / 1000), count - 1)
    candidates = np.flatnonzero((lags >= 0) & (lags <= max_lag))
    if candidates.size == 0:
        return 0
    peak = candidates[int(np.argmax(correlation[candidates]))]
    return int(lags[peak])


def _vpu_threshold(vpu: np.ndarray, block_size: int) -> float:
    padded = np.pad(vpu, (0, (-len(vpu)) % block_size))
    frames = padded.reshape(-1, block_size)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return max(1e-4, float(np.percentile(rms, 90)) * 0.35)


def apply_aec(
    far_end: np.ndarray,
    near_end: np.ndarray,
    sample_rate: int,
    vpu: Optional[np.ndarray] = None,
    filter_ms: float = 128.0,
    block_ms: float = 20.0,
    mu: float = 0.2,
    delay_samples: Optional[int] = None,
    max_delay_ms: float = 200.0,
    max_filter_norm: float = 2.0,
    leakage: float = 1e-4,
    inactive_gain: float = 1.0,
    release_ms: float = 0.0,
) -> Dict[str, object]:
    far = _as_1d(far_end, "far_end")
    near = _as_1d(near_end, "near_end")
    if len(far) != len(near):
        raise ValueError("far_end and near_end must have the same length")
    if sample_rate <= 0 or filter_ms <= 0 or block_ms <= 0:
        raise ValueError("sample_rate, filter_ms, and block_ms must be positive")
    if not 0 < mu <= 1:
        raise ValueError("mu must be in (0, 1]")
    if max_filter_norm <= 0 or not 0 <= leakage < 1:
        raise ValueError("invalid filter stability parameters")
    if not 0 <= inactive_gain <= 1 or release_ms < 0:
        raise ValueError("invalid inactivity gate parameters")
    if vpu is not None:
        vpu = _as_1d(vpu, "vpu")
        if len(vpu) != len(near):
            raise ValueError("vpu and near_end must have the same length")

    delay = estimate_delay(far, near, sample_rate, max_delay_ms) if delay_samples is None else int(delay_samples)
    if delay < 0 or delay >= len(far):
        raise ValueError("delay_samples is outside the signal")
    aligned = far.copy() if delay == 0 else np.zeros_like(far)
    if delay:
        aligned[delay:] = far[:-delay]

    filter_length = max(1, int(sample_rate * filter_ms / 1000))
    block_size = max(1, int(sample_rate * block_ms / 1000))
    fft_size = 1 << (filter_length + block_size - 2).bit_length()
    weights = np.zeros(filter_length, dtype=np.float64)
    frequency_response = np.fft.rfft(weights, n=fft_size)
    power = np.full(fft_size // 2 + 1, 1e-6, dtype=np.float64)
    history = np.zeros(filter_length - 1, dtype=np.float64)
    echo_estimate = np.zeros_like(near)
    output = np.zeros_like(near)
    threshold = _vpu_threshold(vpu, block_size) if vpu is not None else float("inf")
    adaptation_blocks = 0
    double_talk_blocks = 0
    inactive_blocks = 0
    gated_blocks = 0

    for start in range(0, len(near), block_size):
        end = min(start + block_size, len(near))
        current = end - start
        extended = np.concatenate((history, aligned[start:end]))
        spectrum = np.fft.rfft(extended, n=fft_size)
        convolved = np.fft.irfft(frequency_response * spectrum, n=fft_size)
        estimated = convolved[filter_length - 1:filter_length - 1 + current]
        echo_estimate[start:end] = estimated
        error = near[start:end] - estimated
        output[start:end] = error

        near_active = False
        if vpu is not None:
            near_active = float(np.sqrt(np.mean(np.square(vpu[start:end])))) >= threshold
        if near_active:
            double_talk_blocks += 1
            inactive_blocks = 0
        else:
            inactive_blocks += 1
        gate_open = vpu is None or near_active or inactive_blocks * block_ms < release_ms
        if gate_open or inactive_gain == 1.0:
            output[start:end] = error
        else:
            output[start:end] = error * inactive_gain
            gated_blocks += 1
        if not near_active:
            error_buffer = np.zeros(fft_size, dtype=np.float64)
            error_buffer[filter_length - 1:filter_length - 1 + current] = error
            error_spectrum = np.fft.rfft(error_buffer)
            power = 0.9 * power + 0.1 * np.square(np.abs(spectrum))
            frequency_response += mu * np.conj(spectrum) * error_spectrum / (power + 1e-8)
            weights = np.fft.irfft(frequency_response, n=fft_size)
            weights[filter_length:] = 0.0
            weights *= 1.0 - leakage
            norm = float(np.linalg.norm(weights))
            if norm > max_filter_norm:
                weights *= max_filter_norm / norm
            frequency_response = np.fft.rfft(weights, n=fft_size)
            adaptation_blocks += 1
        history = extended[-(filter_length - 1):] if filter_length > 1 else np.zeros(0)

    return {
        "output": output,
        "echo_estimate": echo_estimate,
        "delay_samples": delay,
        "delay_ms": delay * 1000.0 / sample_rate,
        "filter": weights,
        "adaptation_blocks": adaptation_blocks,
        "double_talk_blocks": double_talk_blocks,
        "gated_blocks": gated_blocks,
    }


class AdaptiveVpuThreshold:
    def __init__(
        self,
        block_ms: float = 20.0,
        history_blocks: int = 50,
        min_threshold: float = 1e-4,
        activation_ratio: float = 0.35,
    ) -> None:
        if block_ms <= 0 or history_blocks < 3 or min_threshold < 0 or not 0 < activation_ratio < 1:
            raise ValueError("invalid adaptive VPU threshold configuration")
        self.block_ms = block_ms
        self.history_blocks = history_blocks
        self.min_threshold = min_threshold
        self.activation_ratio = activation_ratio
        self.history = []

    def update(self, block_rms: float) -> tuple[bool, float]:
        if block_rms < 0 or not np.isfinite(block_rms):
            raise ValueError("block_rms must be finite and non-negative")
        self.history.append(float(block_rms))
        if len(self.history) > self.history_blocks:
            self.history = self.history[-self.history_blocks:]
        if len(self.history) < 3:
            threshold = max(self.min_threshold, block_rms * 0.5)
        else:
            values = np.asarray(self.history, dtype=np.float64)
            floor = float(np.percentile(values, 20))
            peak = float(np.percentile(values, 95))
            threshold = max(self.min_threshold, floor + self.activation_ratio * (peak - floor), peak * 0.5)
        return bool(block_rms > threshold), float(threshold)


class StreamingAEC:
    def __init__(
        self,
        sample_rate: int,
        filter_ms: float = 128.0,
        block_ms: float = 20.0,
        mu: float = 0.2,
        delay_samples: int = 0,
        max_filter_norm: float = 2.0,
        leakage: float = 1e-4,
        vpu_threshold: Optional[Union[float, AdaptiveVpuThreshold]] = None,
        inactive_gain: float = 1.0,
        release_ms: float = 0.0,
    ):
        if sample_rate <= 0 or filter_ms <= 0 or block_ms <= 0:
            raise ValueError("sample_rate, filter_ms, and block_ms must be positive")
        if not 0 < mu <= 1 or max_filter_norm <= 0 or not 0 <= leakage < 1:
            raise ValueError("invalid AEC stability parameters")
        if delay_samples < 0:
            raise ValueError("delay_samples must be non-negative")
        if not 0 <= inactive_gain <= 1 or release_ms < 0:
            raise ValueError("invalid inactivity gate parameters")
        self.sample_rate = sample_rate
        self.block_ms = block_ms
        self.block_size = max(1, int(sample_rate * block_ms / 1000))
        self.filter_length = max(1, int(sample_rate * filter_ms / 1000))
        self.fft_size = 1 << (self.filter_length + self.block_size - 2).bit_length()
        self.mu = mu
        self.delay_samples = int(delay_samples)
        self.max_filter_norm = max_filter_norm
        self.leakage = leakage
        self.vpu_threshold = vpu_threshold
        self.inactive_gain = inactive_gain
        self.release_ms = release_ms
        self.reset()

    def reset(self) -> None:
        self.frequency_response = np.fft.rfft(np.zeros(self.filter_length), n=self.fft_size)
        self.power = np.full(self.fft_size // 2 + 1, 1e-6, dtype=np.float64)
        self.history = np.zeros(self.filter_length - 1, dtype=np.float64)
        self.far_delay = np.zeros(self.delay_samples, dtype=np.float64)
        self.adaptation_blocks = 0
        self.double_talk_blocks = 0
        self.inactive_blocks = 0
        self.gated_blocks = 0

    @property
    def filter(self) -> np.ndarray:
        return np.fft.irfft(self.frequency_response, n=self.fft_size)[:self.filter_length]

    def push(
        self,
        far_block: np.ndarray,
        near_block: np.ndarray,
        vpu_block: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        far = _as_1d(far_block, "far_block")
        near = _as_1d(near_block, "near_block")
        if len(far) != self.block_size or len(near) != self.block_size:
            raise ValueError(f"expected {self.block_size} samples per block")
        if vpu_block is not None:
            vpu = _as_1d(vpu_block, "vpu_block")
            if len(vpu) != self.block_size:
                raise ValueError(f"expected {self.block_size} VPU samples per block")
            if self.vpu_threshold is None:
                raise ValueError("vpu_threshold must be set before using VPU gating")
        else:
            vpu = None

        extended_far = np.concatenate((self.far_delay, far))
        aligned = extended_far[:self.block_size]
        self.far_delay = extended_far[self.block_size:][-self.delay_samples:] if self.delay_samples else np.zeros(0)
        extended = np.concatenate((self.history, aligned))
        spectrum = np.fft.rfft(extended, n=self.fft_size)
        convolved = np.fft.irfft(self.frequency_response * spectrum, n=self.fft_size)
        estimated = convolved[self.filter_length - 1:self.filter_length - 1 + self.block_size]
        error = near - estimated

        near_active = False
        if vpu is not None:
            block_rms = float(np.sqrt(np.mean(np.square(vpu))))
            if isinstance(self.vpu_threshold, AdaptiveVpuThreshold):
                near_active, _ = self.vpu_threshold.update(block_rms)
            else:
                near_active = block_rms >= self.vpu_threshold
        if near_active:
            self.double_talk_blocks += 1
            self.inactive_blocks = 0
        else:
            self.inactive_blocks += 1
        gate_open = vpu is None or near_active or self.inactive_blocks * self.block_ms < self.release_ms
        gated = vpu is not None and not gate_open and self.inactive_gain != 1.0
        output = error * self.inactive_gain if gated else error
        if gated:
            self.gated_blocks += 1
        if not near_active:
            error_buffer = np.zeros(self.fft_size, dtype=np.float64)
            error_buffer[self.filter_length - 1:self.filter_length - 1 + self.block_size] = error
            error_spectrum = np.fft.rfft(error_buffer)
            self.power = 0.9 * self.power + 0.1 * np.square(np.abs(spectrum))
            self.frequency_response += self.mu * np.conj(spectrum) * error_spectrum / (self.power + 1e-8)
            weights = np.fft.irfft(self.frequency_response, n=self.fft_size)
            weights[self.filter_length:] = 0.0
            weights *= 1.0 - self.leakage
            norm = float(np.linalg.norm(weights))
            if norm > self.max_filter_norm:
                weights *= self.max_filter_norm / norm
            self.frequency_response = np.fft.rfft(weights, n=self.fft_size)
            self.adaptation_blocks += 1
        self.history = extended[-(self.filter_length - 1):] if self.filter_length > 1 else np.zeros(0)
        return {"output": output, "echo_estimate": estimated, "near_active": near_active, "gated": gated}

    def flush(self) -> list[Dict[str, object]]:
        blocks = int(np.ceil((self.delay_samples + self.filter_length) / self.block_size))
        zeros = np.zeros(self.block_size, dtype=np.float64)
        return [self.push(zeros, zeros) for _ in range(blocks)]
