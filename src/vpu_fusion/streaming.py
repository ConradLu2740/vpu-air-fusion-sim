import time
from collections import deque
from typing import Deque, List, Optional

import numpy as np
import torch

from .aec import StreamingAEC
from .config import SimConfig, StreamingConfig
from .model import FusionNet, apply_neural_fusion
from .quality import VpuFusionConfidence, VpuQualityMonitor
from .rules import denoise_air_only


class StreamingFusionEngine:
    def __init__(
        self,
        model: FusionNet,
        config: SimConfig,
        streaming: Optional[StreamingConfig] = None,
        device: Optional[torch.device] = None,
        safety_gain: Optional[float] = None,
        aec: Optional[StreamingAEC] = None,
        vpu_monitor: Optional[VpuQualityMonitor] = None,
        confidence_monitor: Optional[VpuFusionConfidence] = None,
        air_only_fallback: bool = True,
    ):
        self.model = model
        self.config = config
        self.streaming = streaming or StreamingConfig()
        self.device = device or next(model.parameters()).device
        self.safety_gain = safety_gain
        self.aec = aec
        self.vpu_monitor = vpu_monitor
        self.confidence_monitor = confidence_monitor
        self.air_only_fallback = air_only_fallback
        self.chunk_samples = max(1, int(config.sample_rate * self.streaming.chunk_ms / 1000))
        self.history_samples = max(0, int(config.sample_rate * self.streaming.history_ms / 1000))
        self.lookahead_samples = max(0, int(config.sample_rate * self.streaming.lookahead_ms / 1000))
        self.lookahead_blocks = int(np.ceil(self.lookahead_samples / self.chunk_samples))
        self.reset()

    def reset(self) -> None:
        self.air_history = np.zeros(self.history_samples, dtype=np.float64)
        self.vpu_history = np.zeros(self.history_samples, dtype=np.float64)
        self.pending_air: Deque[np.ndarray] = deque()
        self.pending_vpu: Deque[np.ndarray] = deque()
        self.total_input_samples = 0
        self.total_output_samples = 0
        self.last_processing_seconds = 0.0
        self.pending_processing_seconds = 0.0
        self.last_aec_result = None
        self.last_vpu_quality = None
        self.last_confidence = None
        if self.aec is not None:
            self.aec.reset()

    def _process(
        self,
        current_air: np.ndarray,
        current_vpu: np.ndarray,
        future_air: np.ndarray,
        future_vpu: np.ndarray,
    ) -> np.ndarray:
        segment_air = np.concatenate((self.air_history, current_air, future_air))
        segment_vpu = np.concatenate((self.vpu_history, current_vpu, future_vpu))
        started = time.perf_counter()
        vpu_unusable = self.vpu_monitor is not None and self.last_vpu_quality is not None and not self.last_vpu_quality["usable"]
        low_confidence = self.confidence_monitor is not None and self.last_confidence is not None and not self.last_confidence["usable"]
        if (vpu_unusable or low_confidence) and self.air_only_fallback:
            processed = denoise_air_only(segment_air, self.config)
        else:
            processed = apply_neural_fusion(
                segment_air, segment_vpu, self.model, self.config,
                device=self.device, safety_gain=self.safety_gain,
            )
        self.last_processing_seconds = time.perf_counter() - started + self.pending_processing_seconds
        self.pending_processing_seconds = 0.0
        output = processed[self.history_samples:self.history_samples + self.chunk_samples].copy()
        self.air_history = np.concatenate((self.air_history, current_air))[-self.history_samples:] if self.history_samples else np.zeros(0)
        self.vpu_history = np.concatenate((self.vpu_history, current_vpu))[-self.history_samples:] if self.history_samples else np.zeros(0)
        self.total_output_samples += len(output)
        return output

    def push(
        self,
        air_block: np.ndarray,
        vpu_block: np.ndarray,
        far_block: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        air = np.asarray(air_block, dtype=np.float64)
        vpu = np.asarray(vpu_block, dtype=np.float64)
        if air.ndim != 1 or vpu.ndim != 1 or len(air) != len(vpu):
            raise ValueError("air_block and vpu_block must be one-dimensional and aligned")
        if len(air) != self.chunk_samples:
            raise ValueError(f"expected {self.chunk_samples} samples per block")
        if not np.isfinite(air).all() or not np.isfinite(vpu).all():
            raise ValueError("input block contains non-finite values")
        if self.vpu_monitor is not None:
            self.last_vpu_quality = self.vpu_monitor.update(vpu)
        if self.confidence_monitor is not None:
            self.last_confidence = self.confidence_monitor.update(air, vpu)
        if self.aec is not None:
            if far_block is None:
                raise ValueError("far_block is required when AEC is enabled")
            far = np.asarray(far_block, dtype=np.float64)
            if far.ndim != 1 or len(far) != self.chunk_samples or not np.isfinite(far).all():
                raise ValueError("far_block must be a finite one-dimensional block")
            started = time.perf_counter()
            self.last_aec_result = self.aec.push(far, air, vpu)
            self.pending_processing_seconds += time.perf_counter() - started
            air = np.asarray(self.last_aec_result["output"], dtype=np.float64)
        elif far_block is not None:
            raise ValueError("far_block requires a StreamingAEC instance")
        self.pending_air.append(air.copy())
        self.pending_vpu.append(vpu.copy())
        self.total_input_samples += len(air)
        if len(self.pending_air) < 1 + self.lookahead_blocks:
            return None
        current_air = self.pending_air.popleft()
        current_vpu = self.pending_vpu.popleft()
        future_air = np.concatenate(list(self.pending_air)[:self.lookahead_blocks]) if self.lookahead_blocks else np.zeros(0)
        future_vpu = np.concatenate(list(self.pending_vpu)[:self.lookahead_blocks]) if self.lookahead_blocks else np.zeros(0)
        return self._process(current_air, current_vpu, future_air, future_vpu)

    def finish(self) -> List[np.ndarray]:
        outputs = []
        while self.pending_air:
            current_air = self.pending_air.popleft()
            current_vpu = self.pending_vpu.popleft()
            future_air = np.concatenate(list(self.pending_air)[:self.lookahead_blocks]) if self.lookahead_blocks and self.pending_air else np.zeros(0)
            future_vpu = np.concatenate(list(self.pending_vpu)[:self.lookahead_blocks]) if self.lookahead_blocks and self.pending_vpu else np.zeros(0)
            if len(future_air) < self.lookahead_samples:
                pad = self.lookahead_samples - len(future_air)
                future_air = np.pad(future_air, (0, pad))
                future_vpu = np.pad(future_vpu, (0, pad))
            outputs.append(self._process(current_air, current_vpu, future_air, future_vpu))
        return outputs
