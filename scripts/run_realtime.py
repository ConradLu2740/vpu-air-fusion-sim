import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.aec import AdaptiveVpuThreshold, StreamingAEC, estimate_delay
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.model import FusionNet
from vpu_fusion.quality import VpuFusionConfidence, VpuQualityMonitor
from vpu_fusion.streaming import StreamingFusionEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fusion model in 20 ms blocks.")
    parser.add_argument("--air", type=Path, required=True, help="Air-microphone WAV.")
    parser.add_argument("--vpu", type=Path, required=True, help="VPU WAV.")
    parser.add_argument("--far", type=Path, help="Optional far-end reference WAV for AEC.")
    parser.add_argument("--aec", action="store_true", help="Enable streaming AEC before fusion.")
    parser.add_argument("--vpu-confidence-gate", action="store_true", help="Fall back to air-only when VPU confidence is low.")
    parser.add_argument("--inactive-gain", type=float, default=0.1, help="Output gain after VPU inactivity release.")
    parser.add_argument("--release-ms", type=float, default=150.0, help="Keep gate open this long after near-end speech.")
    parser.add_argument("--model", type=Path, default=Path("outputs_aec_finetune/models/neural_fusion_100ms_aec.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs_low_latency/realtime_output.wav"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs_low_latency/realtime_metrics.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--realtime", action="store_true", help="Pace blocks to 20 ms wall-clock cadence.")
    parser.add_argument("--play", action="store_true", help="Play output through sounddevice.")
    return parser.parse_args()


def load_audio(path: Path, sample_rate: int) -> np.ndarray:
    audio, rate = sf.read(path, always_2d=False)
    array = np.asarray(audio, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if rate != sample_rate:
        array = resample_poly(array, sample_rate, rate)
    return array


def summarize(timings: list[float], duration: float, overruns: int, latency_ms: float) -> dict:
    values = np.asarray(timings, dtype=np.float64) * 1000.0
    return {
        "blocks": int(len(values)),
        "audio_duration_seconds": duration,
        "algorithmic_latency_ms": latency_ms,
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
        "overruns_20ms": int(overruns),
        "real_time_factor": float(np.sum(values) / 1000.0 / duration),
    }


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    streaming = StreamingConfig(**checkpoint.get("streaming", {}))
    model = FusionNet(in_channels=2, mask_max=config.mask_max)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    device = torch.device(args.device)
    model.to(device)

    air = load_audio(args.air, config.sample_rate)
    vpu = load_audio(args.vpu, config.sample_rate)
    if args.aec and args.far is None:
        raise ValueError("--aec requires --far")
    if args.far is not None and not args.aec:
        raise ValueError("--far requires --aec")
    far = load_audio(args.far, config.sample_rate) if args.far is not None else None
    length = min(len(air), len(vpu)) if far is None else min(len(air), len(vpu), len(far))
    air = air[:length]
    vpu = vpu[:length]
    if far is not None:
        far = far[:length]
    block_samples = max(1, int(config.sample_rate * streaming.chunk_ms / 1000))
    if length % block_samples:
        pad = block_samples - length % block_samples
        air = np.pad(air, (0, pad))
        vpu = np.pad(vpu, (0, pad))
        if far is not None:
            far = np.pad(far, (0, pad))
    aec = None
    if far is not None:
        delay = estimate_delay(far, air, config.sample_rate)
        aec = StreamingAEC(
            config.sample_rate, delay_samples=delay,
            vpu_threshold=AdaptiveVpuThreshold(block_ms=streaming.chunk_ms),
            inactive_gain=args.inactive_gain, release_ms=args.release_ms,
        )
    engine = StreamingFusionEngine(
        model, config, streaming, device=device, aec=aec,
        vpu_monitor=VpuQualityMonitor(block_samples),
        confidence_monitor=VpuFusionConfidence(block_samples) if args.vpu_confidence_gate else None,
    )

    output_stream = None
    if args.play:
        try:
            import sounddevice as sd
        except ImportError as error:
            raise RuntimeError("install audio support with: python -m pip install -e '.[audio]'") from error
        output_stream = sd.OutputStream(samplerate=config.sample_rate, channels=1, dtype="float32")
        output_stream.start()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    timings = []
    overruns = 0
    deadline = time.perf_counter()
    with sf.SoundFile(args.output, mode="w", samplerate=config.sample_rate, channels=1, subtype="FLOAT") as handle:
        for start in range(0, len(air), engine.chunk_samples):
            far_block = far[start:start + engine.chunk_samples] if far is not None else None
            output = engine.push(
                air[start:start + engine.chunk_samples],
                vpu[start:start + engine.chunk_samples],
                far_block,
            )
            if output is not None:
                handle.write(output)
                if output_stream is not None:
                    output_stream.write(output.astype(np.float32))
                timings.append(engine.last_processing_seconds)
            if args.realtime:
                deadline += engine.chunk_samples / config.sample_rate
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    overruns += 1
        for output in engine.finish():
            handle.write(output)
            if output_stream is not None:
                output_stream.write(output.astype(np.float32))
            timings.append(engine.last_processing_seconds)
    if output_stream is not None:
        output_stream.stop()
        output_stream.close()

    metrics = summarize(
        timings, len(air) / config.sample_rate, overruns,
        streaming.chunk_ms + streaming.lookahead_ms,
    )
    metrics["device"] = str(device)
    metrics["output"] = str(args.output)
    if aec is not None:
        metrics["aec_delay_ms"] = aec.delay_samples * 1000.0 / config.sample_rate
        metrics["aec_adaptation_blocks"] = aec.adaptation_blocks
        metrics["aec_double_talk_blocks"] = aec.double_talk_blocks
        metrics["aec_gated_blocks"] = aec.gated_blocks
        metrics["aec_inactive_gain"] = aec.inactive_gain
        metrics["aec_release_ms"] = aec.release_ms
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
