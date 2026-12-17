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
