import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.model import FusionNet
from vpu_fusion.streaming import StreamingFusionEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the 20 ms streaming fusion engine.")
    parser.add_argument("--model", type=Path, default=Path("outputs_low_latency/models/neural_fusion_100ms.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs_low_latency/benchmark_streaming.json"))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--warmup-blocks", type=int, default=20)
    return parser.parse_args()


def load_speech(path: Path, sample_rate: int) -> np.ndarray:
    audio, rate = sf.read(path, always_2d=False)
    array = np.asarray(audio, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if rate != sample_rate:
        array = resample_poly(array, sample_rate, rate)
    return array


def make_signal(sample_rate: int, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    air_source = load_speech(PROJECT_ROOT / "assets/clean_speech_0.wav", sample_rate)
    vpu_source = load_speech(PROJECT_ROOT / "assets/clean_speech_1.wav", sample_rate)
    count = int(sample_rate * seconds)
    air = np.tile(air_source, int(np.ceil(count / len(air_source))))[:count]
    vpu = np.tile(vpu_source, int(np.ceil(count / len(vpu_source))))[:count]
    return air, vpu


def benchmark(
    model: FusionNet,
    config: SimConfig,
    streaming: StreamingConfig,
    air: np.ndarray,
    vpu: np.ndarray,
    device: torch.device,
    warmup_blocks: int,
) -> dict:
    engine = StreamingFusionEngine(model, config, streaming, device=device)
    timings = []
    output_samples = 0
    for start in range(0, len(air), engine.chunk_samples):
        output = engine.push(air[start:start + engine.chunk_samples], vpu[start:start + engine.chunk_samples])
        if output is not None:
            output_samples += len(output)
            if len(timings) >= warmup_blocks:
                timings.append(engine.last_processing_seconds)
            else:
                timings.append(engine.last_processing_seconds)
    for output in engine.finish():
        output_samples += len(output)
        timings.append(engine.last_processing_seconds)
    measured = np.asarray(timings[warmup_blocks:], dtype=np.float64) * 1000.0
    duration = len(air) / config.sample_rate
    return {
        "device": str(device),
        "blocks": int(len(measured)),
        "output_samples": int(output_samples),
        "audio_duration_seconds": duration,
        "p50_ms": float(np.percentile(measured, 50)),
        "p95_ms": float(np.percentile(measured, 95)),
        "p99_ms": float(np.percentile(measured, 99)),
        "max_ms": float(np.max(measured)),
        "mean_ms": float(np.mean(measured)),
        "overruns_20ms": int(np.sum(measured > 20.0)),
        "real_time_factor": float(np.sum(measured) / 1000.0 / duration),
    }


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    streaming = StreamingConfig(**checkpoint.get("streaming", {}))
    model = FusionNet(in_channels=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    air, vpu = make_signal(config.sample_rate, args.seconds)
    results = {}
    for name in args.devices:
        if name == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(name)
        model.to(device)
        results[name] = benchmark(model, config, streaming, air, vpu, device, args.warmup_blocks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
