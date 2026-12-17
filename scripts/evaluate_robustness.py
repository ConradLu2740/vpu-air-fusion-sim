import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import evaluate_outputs, write_metrics
from vpu_fusion.model import FusionNet, apply_neural_fusion, apply_neural_fusion_streaming
from vpu_fusion.quality import VpuFusionConfidence, VpuQualityMonitor
from vpu_fusion.rules import denoise_air_only, rule_fusion
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.streaming import StreamingFusionEngine
from vpu_fusion.synthesize import generate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate regression and VPU-harm metrics for a fusion checkpoint.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path, default=Path("outputs_final/models/neural_fusion.pt"))
    parser.add_argument("--no-vpu-model", type=Path, default=Path("outputs_final/models/neural_no_vpu.pt"))
    parser.add_argument("--confidence-gate", action="store_true")
    parser.add_argument("--normalize-gain", action="store_true")
    return parser.parse_args()


def load_model(path: Path, device: torch.device, in_channels: int) -> tuple[FusionNet, SimConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    model = FusionNet(in_channels=in_channels, mask_max=config.mask_max).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def gated_streaming(air: np.ndarray, vpu: np.ndarray, model: FusionNet, config: SimConfig, streaming: StreamingConfig, device: torch.device) -> np.ndarray:
    block = int(config.sample_rate * streaming.chunk_ms / 1000)
    engine = StreamingFusionEngine(
        model,
        config,
        streaming,
        device=device,
        vpu_monitor=VpuQualityMonitor(block),
        confidence_monitor=VpuFusionConfidence(block),
    )
    outputs = []
    for start in range(0, len(air), block):
        output = engine.push(air[start:start + block], vpu[start:start + block])
        if output is not None:
            outputs.append(output)
    outputs.extend(engine.finish())
    return np.concatenate(outputs)


def summarize(rows: list[dict]) -> dict:
    methods = ["raw_air", "air_only", "rule", "neural_no_vpu", "baseline_520ms", "proposed_100ms"]
    summary = {}
    for group in ["overall", "wind", "traffic", "chatter", 0.0, 10.0, 20.0]:
        subset = rows if group == "overall" else [row for row in rows if row["noise_type"] == group or row["snr_db"] == group]
        if not subset:
            continue
        summary[str(group)] = {}
        for method in methods:
            values = np.asarray([row[f"{method}_si_snr"] for row in subset], dtype=np.float64)
            summary[str(group)][method] = {
                "si_snr": float(values.mean()),
                "stoi": float(np.mean([row[f"{method}_stoi"] for row in subset])),
                "pesq": float(np.mean([row[f"{method}_pesq"] for row in subset])),
            }
        proposed = summary[str(group)]["proposed_100ms"]["si_snr"]
        summary[str(group)]["proposed_100ms"]["negative_vs_raw_air"] = sum(
            row["proposed_100ms_si_snr"] < row["raw_air_si_snr"] for row in subset
        )
        summary[str(group)]["proposed_100ms"]["negative_vs_no_vpu"] = sum(
            row["proposed_100ms_si_snr"] < row["neural_no_vpu_si_snr"] for row in subset
        )
        summary[str(group)]["proposed_100ms"]["worst_delta_vs_raw_air"] = float(min(
            row["proposed_100ms_si_snr"] - row["raw_air_si_snr"] for row in subset
        ))
        summary[str(group)]["proposed_100ms"]["worst_delta_vs_no_vpu"] = float(min(
            row["proposed_100ms_si_snr"] - row["neural_no_vpu_si_snr"] for row in subset
        ))
        summary[str(group)]["samples"] = len(subset)
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SimConfig(duration=3.0, seed=42)
    samples = generate_dataset(
        config,
        cache_dir=PROJECT_ROOT / "assets",
        utterance_count=50,
        noise_realizations=2,
        randomize_physics=True,
    )
    _, _, test_samples = split_samples_by_voice(samples, seed=42)
    proposed, proposed_config = load_model(args.model, device, in_channels=2)
    baseline, baseline_config = load_model(args.baseline_model, device, in_channels=2)
    no_vpu, _ = load_model(args.no_vpu_model, device, in_channels=1)
    streaming = StreamingConfig(**torch.load(args.model, map_location="cpu", weights_only=False).get("streaming", {}))
    outputs = {}
    for index, sample in enumerate(test_samples, 1):
        air = np.asarray(sample["air"], dtype=np.float64)
        vpu = np.asarray(sample["vpu"], dtype=np.float64)
        rule, _ = rule_fusion(air, vpu, config)
        if args.confidence_gate:
            enhanced = gated_streaming(air, vpu, proposed, proposed_config, streaming, device)
        else:
            enhanced = apply_neural_fusion_streaming(
                air,
                vpu,
                proposed,
                proposed_config,
                device=device,
                chunk_ms=streaming.chunk_ms,
                lookahead_ms=streaming.lookahead_ms,
                history_ms=streaming.history_ms,
                normalize_gain=args.normalize_gain,
            )
        outputs[str(sample["name"])] = {
            "raw_air": air,
            "air_only": denoise_air_only(air, config),
            "rule": rule,
            "neural_no_vpu": apply_neural_fusion(air, None, no_vpu, baseline_config, device=device, normalize_gain=args.normalize_gain),
            "baseline_520ms": apply_neural_fusion(air, vpu, baseline, baseline_config, device=device, normalize_gain=args.normalize_gain),
            "proposed_100ms": enhanced,
        }
        if index % 30 == 0:
            print(f"evaluated={index}/{len(test_samples)}", flush=True)
    rows = evaluate_outputs(test_samples, outputs, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(rows, args.output_dir)
    summary = summarize(rows)
    (args.output_dir / "robustness_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
