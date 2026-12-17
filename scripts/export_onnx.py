import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.model import FusionNet, apply_neural_fusion
from vpu_fusion.onnx_runtime import OnnxFusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the fusion CNN to ONNX and validate waveform inference.")
    parser.add_argument("--model", type=Path, default=Path("outputs_aec_finetune/models/neural_fusion_100ms_aec.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_low_latency/onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--benchmark-blocks", type=int, default=200)
    return parser.parse_args()


def export_cnn(model: FusionNet, path: Path, opset: int) -> None:
    dummy = torch.randn(1, 2, 257, 31)
    torch.onnx.export(
        model, dummy, path, opset_version=opset, input_names=["features"], output_names=["mask"],
        dynamic_axes={"features": {2: "freq", 3: "frames"}, "mask": {2: "freq", 3: "frames"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(path))


def cnn_parity(model: FusionNet, session: ort.InferenceSession, rng: np.random.Generator) -> list[dict]:
    rows = []
    for frames in (31, 301):
        features = rng.standard_normal((1, 2, 257, frames)).astype(np.float32)
        with torch.no_grad():
            reference = model(torch.from_numpy(features)).numpy()
        output = session.run(None, {"features": features})[0]
        difference = np.abs(output - reference)
        rows.append({
            "frames": frames,
            "max_abs_difference": float(np.max(difference)),
            "mean_abs_difference": float(np.mean(difference)),
        })
    return rows


def waveform_parity(
    model: FusionNet,
    config: SimConfig,
    onnx_fusion: OnnxFusion,
    rng: np.random.Generator,
) -> list[dict]:
    rows = []
    for samples in (4800, 48000):
        air = rng.standard_normal(samples).astype(np.float32)
        vpu = rng.standard_normal(samples).astype(np.float32)
        reference = apply_neural_fusion(air, vpu, model, config, device=torch.device("cpu"))
        output = onnx_fusion(air, vpu)
        assert output.shape == reference.shape
        difference = np.abs(output - reference)
        rows.append({
            "samples": samples,
            "max_abs_difference": float(np.max(difference)),
            "mean_abs_difference": float(np.mean(difference)),
            "relative_l2": float(np.linalg.norm(output - reference) / (np.linalg.norm(reference) + 1e-12)),
        })
    return rows


def benchmark(onnx_fusion: OnnxFusion, rng: np.random.Generator, blocks: int) -> dict:
    air = rng.standard_normal(4800).astype(np.float32)
    vpu = rng.standard_normal(4800).astype(np.float32)
    for _ in range(20):
        onnx_fusion(air, vpu)
    timings = []
    for _ in range(blocks):
        started = time.perf_counter()
        onnx_fusion(air, vpu)
        timings.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(timings)
    return {
        "blocks": blocks,
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    streaming = StreamingConfig(**checkpoint.get("streaming", {}))
    model = FusionNet(in_channels=2, mask_max=config.mask_max)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cnn_path = args.output_dir / "fusion_cnn.onnx"
    export_cnn(model, cnn_path, args.opset)

    rng = np.random.default_rng(42)
    session = ort.InferenceSession(str(cnn_path), providers=["CPUExecutionProvider"])
    onnx_fusion = OnnxFusion(cnn_path, config)
    report = {
        "opset": args.opset,
        "cnn_path": str(cnn_path),
        "waveform_mode": "external_stft",
        "streaming": streaming.__dict__,
        "cnn_parity": cnn_parity(model, session, rng),
        "waveform_parity": waveform_parity(model, config, onnx_fusion, rng),
        "benchmark": benchmark(onnx_fusion, rng, args.benchmark_blocks),
    }
    assert max(row["max_abs_difference"] for row in report["cnn_parity"]) < 1e-5
    assert max(row["relative_l2"] for row in report["waveform_parity"]) < 1e-5
    assert report["benchmark"]["p99_ms"] < 20.0
    output = args.output_dir / "validation.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
