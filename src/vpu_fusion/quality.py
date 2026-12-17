from typing import Dict

import numpy as np


class VpuQualityMonitor:
    def __init__(
        self,
        block_size: int,
        min_rms: float = 1e-4,
        silence_blocks: int = 5,
        clip_threshold: float = 0.999,
    ) -> None:
        if block_size < 1 or min_rms < 0 or silence_blocks < 1 or not 0 < clip_threshold <= 1:
            raise ValueError("invalid VPU quality monitor configuration")
        self.block_size = block_size
        self.min_rms = min_rms
        self.silence_blocks = silence_blocks
        self.clip_threshold = clip_threshold
        self.silent_count = 0
        self.last_result: Dict[str, object] = {"usable": True, "reason": "ok"}

    def update(self, block: np.ndarray) -> Dict[str, object]:
        array = np.asarray(block, dtype=np.float64)
        if array.ndim != 1 or len(array) != self.block_size or not np.isfinite(array).all():
            raise ValueError("VPU block must be a finite one-dimensional block of the configured size")
        rms = float(np.sqrt(np.mean(array**2)))
        clipped_fraction = float(np.mean(np.abs(array) >= self.clip_threshold))
        constant = float(np.std(array)) <= 1e-8
        if clipped_fraction > 0.01:
            reason = "clipped"
        elif constant and rms >= self.min_rms:
            reason = "constant"
        elif rms < self.min_rms:
            self.silent_count += 1
            reason = "silence" if self.silent_count >= self.silence_blocks else "ok"
        else:
            self.silent_count = 0
            reason = "ok"
        self.last_result = {
            "usable": reason == "ok",
            "reason": reason,
            "rms": rms,
            "clipped_fraction": clipped_fraction,
            "silent_blocks": self.silent_count,
        }
        return self.last_result


class VpuFusionConfidence:
    def __init__(self, block_size: int, min_confidence: float = 0.25, smoothing: float = 0.25):
        if block_size < 1 or not 0.0 <= min_confidence <= 1.0 or not 0.0 <= smoothing <= 1.0:
            raise ValueError("invalid VPU fusion confidence configuration")
        self.block_size = block_size
        self.min_confidence = min_confidence
        self.smoothing = smoothing
        self.confidence = 0.0
        self.last_result: Dict[str, object] = {"usable": False, "confidence": 0.0, "reason": "uninitialized"}

    def update(self, air_block: np.ndarray, vpu_block: np.ndarray) -> Dict[str, object]:
        air = np.asarray(air_block, dtype=np.float64)
        vpu = np.asarray(vpu_block, dtype=np.float64)
        if air.ndim != 1 or vpu.ndim != 1 or len(air) != self.block_size or len(vpu) != self.block_size:
            raise ValueError("air and VPU blocks must match the configured block size")
        if not np.isfinite(air).all() or not np.isfinite(vpu).all():
            raise ValueError("air and VPU blocks must be finite")
        air_rms = float(np.sqrt(np.mean(air**2) + 1e-12))
        vpu_rms = float(np.sqrt(np.mean(vpu**2) + 1e-12))
        frame = max(1, self.block_size // 4)
        usable_samples = len(air) // frame * frame
        air_envelope = np.sqrt(np.mean(air[:usable_samples].reshape(-1, frame) ** 2, axis=-1) + 1e-12)
        vpu_envelope = np.sqrt(np.mean(vpu[:usable_samples].reshape(-1, frame) ** 2, axis=-1) + 1e-12)
        if len(air_envelope) > 1 and np.std(air_envelope) > 1e-8 and np.std(vpu_envelope) > 1e-8:
            correlation = float(np.corrcoef(air_envelope, vpu_envelope)[0, 1])
        else:
            correlation = 0.0
        energy_ratio = vpu_rms / max(air_rms, 1e-8)
        energy_score = float(np.clip(energy_ratio / 0.02, 0.0, 1.0))
        correlation_score = float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))
        target = energy_score * correlation_score
        self.confidence = float((1.0 - self.smoothing) * self.confidence + self.smoothing * target)
        usable = self.confidence >= self.min_confidence
        reason = "ok" if usable else ("low_vpu_energy" if energy_score < 0.1 else "low_air_vpu_correlation")
        self.last_result = {
            "usable": usable,
            "confidence": self.confidence,
            "reason": reason,
            "correlation": correlation,
            "energy_ratio": energy_ratio,
        }
        return self.last_result
