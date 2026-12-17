import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import intelligibility_metrics, si_snr
from vpu_fusion.model import FusionNet, apply_neural_fusion, apply_neural_fusion_streaming
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset
from vpu_fusion.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a 100 ms streaming fusion model.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_low_latency"))
    parser.add_argument("--baseline-model", type=Path, default=Path("outputs_final/models/neural_fusion.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spectral-loss-weight", type=float, default=0.2)
    parser.add_argument("--high-snr-loss-weight", type=float, default=2.0)
    parser.add_argument("--regression-loss-weight", type=float, default=0.5)
    parser.add_argument("--vpu-dropout-prob", type=float, default=0.25)
    parser.add_argument("--air-only-consistency-weight", type=float, default=0.2)
    parser.add_argument("--mask-max", type=float, default=1.0)
    parser.add_argument("--air-only-model", type=Path, default=Path("outputs_final/models/neural_no_vpu.pt"))
    parser.add_argument("--normalize-gain", action="store_true")
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> tuple[FusionNet, SimConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    model = FusionNet(in_channels=2, mask_max=config.mask_max).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def summarize(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    groups = {"overall": rows}
    groups.update({noise: [row for row in rows if row["noise_type"] == noise] for noise in sorted({str(row["noise_type"]) for row in rows})})
    summary = {}
    for name, subset in groups.items():
        summary[name] = {}
        for method in ("baseline_520ms", "low_latency_100ms"):
            for metric in ("si_snr", "stoi", "pesq"):
                values = np.asarray([row[f"{method}_{metric}"] for row in subset], dtype=np.float64)
                finite = values[np.isfinite(values)]
                summary[name][f"{method}_{metric}"] = float(np.mean(finite)) if finite.size else float("nan")
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SimConfig(
        duration=3.0,
        seed=args.seed,
        spectral_loss_weight=args.spectral_loss_weight,
        high_snr_loss_weight=args.high_snr_loss_weight,
        regression_loss_weight=args.regression_loss_weight,
        vpu_dropout_prob=args.vpu_dropout_prob,
        air_only_consistency_weight=args.air_only_consistency_weight,
        mask_max=args.mask_max,
    )
    streaming = StreamingConfig(chunk_ms=20.0, history_ms=200.0, lookahead_ms=80.0)
    samples = generate_dataset(
        config, cache_dir=PROJECT_ROOT / "assets", utterance_count=50,
        noise_realizations=2, randomize_physics=True,
    )
    train_samples, validation_samples, test_samples = split_samples_by_voice(samples, seed=args.seed)
    split_voices = {
        "train": sorted({str(sample["source_voice"]) for sample in train_samples}),
        "validation": sorted({str(sample["source_voice"]) for sample in validation_samples}),
        "test": sorted({str(sample["source_voice"]) for sample in test_samples}),
    }
    print(f"device={device} train={len(train_samples)} validation={len(validation_samples)} test={len(test_samples)}", flush=True)

    air_only_checkpoint = torch.load(args.air_only_model, map_location=device, weights_only=False)
    air_only_config = SimConfig(**air_only_checkpoint.get("config", {}))
    air_only_teacher = FusionNet(in_channels=1, mask_max=air_only_config.mask_max).to(device)
    air_only_teacher.load_state_dict(air_only_checkpoint["state_dict"])
    air_only_teacher.eval()

    model = train_model(
        train_samples, config, use_vpu=True, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed, device=device,
        validation_samples=validation_samples, patience=10,
        checkpoint_path=args.output_dir / "checkpoints/latest.pt",
        streaming=streaming,
        air_only_teacher=air_only_teacher,
    )
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": asdict(config),
        "streaming": asdict(streaming),
        "best_validation_si_snr": model.best_validation_si_snr,
        "best_epoch": model.best_epoch,
        "history": model.history,
        "split_method": "deterministic_voice_hash_ranking",
        "split_voices": split_voices,
    }, model_dir / "neural_fusion_100ms.pt")

    baseline_checkpoint = torch.load(args.baseline_model, map_location="cpu", weights_only=False)
    if baseline_checkpoint.get("split_method") not in (None, "deterministic_voice_hash_ranking"):
        raise ValueError("baseline model uses an incompatible data split")
    if baseline_checkpoint.get("split_voices") and baseline_checkpoint["split_voices"] != split_voices:
        raise ValueError("baseline model uses a different voice split")
    if "split_method" not in baseline_checkpoint:
        print("warning: baseline checkpoint has no voice-split metadata", file=sys.stderr)
    baseline, baseline_config = load_model(args.baseline_model, device)
    rows = []
    for sample in test_samples:
        air = np.asarray(sample["air"], dtype=np.float64)
        vpu = np.asarray(sample["vpu"], dtype=np.float64)
        clean = np.asarray(sample["clean"], dtype=np.float64)
        baseline_output = apply_neural_fusion(
            air, vpu, baseline, baseline_config, device=device,
            normalize_gain=args.normalize_gain,
        )
        low_latency_output = apply_neural_fusion_streaming(
            air, vpu, model, config, device=device,
            chunk_ms=streaming.chunk_ms,
            lookahead_ms=streaming.lookahead_ms,
            history_ms=streaming.history_ms,
            normalize_gain=args.normalize_gain,
        )
        row = {
            "name": str(sample["name"]),
            "noise_type": str(sample["noise_type"]),
            "snr_db": float(sample["snr_db"]),
        }
        for method, output in (("baseline_520ms", baseline_output), ("low_latency_100ms", low_latency_output)):
            metrics = intelligibility_metrics(clean, output, config.sample_rate)
            row[f"{method}_si_snr"] = si_snr(clean, output)
            row[f"{method}_stoi"] = metrics["stoi"]
            row[f"{method}_pesq"] = metrics["pesq"]
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2, allow_nan=False)
    summary = summarize(rows)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    manifest = {
        "device": str(device),
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "test_samples": len(test_samples),
        "split_method": "deterministic_voice_hash_ranking",
        "split_voices": split_voices,
        "streaming": asdict(streaming),
        "algorithmic_latency_ms": streaming.chunk_ms + streaming.lookahead_ms,
        "best_epoch": model.best_epoch,
        "best_validation_si_snr": model.best_validation_si_snr,
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
