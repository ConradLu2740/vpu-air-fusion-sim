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

from vpu_fusion.aec import StreamingAEC, _vpu_threshold, apply_aec, estimate_delay
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.model import FusionNet, apply_neural_fusion_streaming
from vpu_fusion.physics import echo_path
from vpu_fusion.streaming import StreamingFusionEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate streaming AEC and AEC plus CNN.")
    parser.add_argument("--model", type=Path, default=Path("outputs_low_latency/models/neural_fusion_100ms.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs_low_latency/streaming_aec_validation.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def load_speech(path: Path, sample_rate: int) -> np.ndarray:
    audio, rate = sf.read(path, always_2d=False)
    array = np.asarray(audio, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if rate != sample_rate:
        array = resample_poly(array, sample_rate, rate)
    return array


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    sample_rate = 16000
    far = load_speech(PROJECT_ROOT / "assets/clean_speech_0.wav", sample_rate)
    near = np.zeros_like(far)
    speech = load_speech(PROJECT_ROOT / "assets/clean_speech_1.wav", sample_rate)
    start = int(2.0 * sample_rate)
    near[start:start + len(speech)] = 0.5 * speech[:len(near) - start]
    echo = echo_path(far, sample_rate, delay_ms=80.0, decay=0.35)
    air = near + echo
    block_samples = int(0.02 * sample_rate)
    pad = (-len(far)) % block_samples
    far = np.pad(far, (0, pad))
    near = np.pad(near, (0, pad))
    air = np.pad(air, (0, pad))
    echo = np.pad(echo, (0, pad))

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    streaming = StreamingConfig(**checkpoint.get("streaming", {}))
    model = FusionNet(in_channels=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    device = torch.device(args.device)
    model.to(device)

    delay = estimate_delay(far, air, sample_rate)
    threshold = _vpu_threshold(near, block_samples)
    offline_aec = apply_aec(far, air, sample_rate, vpu=near)
    reference = apply_neural_fusion_streaming(
        offline_aec["output"], near, model, config, device=device,
        chunk_ms=streaming.chunk_ms,
        lookahead_ms=streaming.lookahead_ms,
        history_ms=streaming.history_ms,
    )
    aec = StreamingAEC(sample_rate, delay_samples=delay, vpu_threshold=threshold)
    engine = StreamingFusionEngine(model, config, streaming, device=device, aec=aec)
    aec_blocks = []
    fusion_blocks = []
    timings = []
    for offset in range(0, len(far), block_samples):
        output = engine.push(
            air[offset:offset + block_samples],
            near[offset:offset + block_samples],
            far[offset:offset + block_samples],
        )
        aec_blocks.append(engine.last_aec_result["output"])
        if output is not None:
            fusion_blocks.append(output)
            timings.append(engine.last_processing_seconds)
    fusion_blocks.extend(engine.finish())
    actual_aec = np.concatenate(aec_blocks)
    actual_fusion = np.concatenate(fusion_blocks)
    aec_difference = float(np.max(np.abs(actual_aec - offline_aec["output"])))
    fusion_difference = float(np.max(np.abs(actual_fusion - reference)))
    assert aec_difference < 1e-12, aec_difference
    assert fusion_difference < 1e-12, fusion_difference

    far_region = slice(sample_rate, int(2.0 * sample_rate))
    erle = 10 * np.log10(np.sum(echo[far_region] ** 2) / np.sum(actual_aec[far_region] ** 2))
    measured = np.asarray(timings, dtype=np.float64) * 1000.0
    report = {
        "device": str(device),
        "delay_ms": delay * 1000.0 / sample_rate,
        "aec_max_abs_difference": aec_difference,
        "fusion_max_abs_difference": fusion_difference,
        "aec_erle": float(erle),
        "p50_ms": float(np.percentile(measured, 50)),
        "p95_ms": float(np.percentile(measured, 95)),
        "p99_ms": float(np.percentile(measured, 99)),
        "max_ms": float(np.max(measured)),
        "overruns_20ms": int(np.sum(measured > 20.0)),
        "aec_adaptation_blocks": aec.adaptation_blocks,
        "aec_double_talk_blocks": aec.double_talk_blocks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
