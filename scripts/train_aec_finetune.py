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

from vpu_fusion.aec import apply_aec
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import intelligibility_metrics, si_snr
from vpu_fusion.model import FusionNet, apply_neural_fusion_streaming
from vpu_fusion.physics import echo_path
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset
from vpu_fusion.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the 100 ms CNN on AEC-processed echo data.")
    parser.add_argument("--base-model", type=Path, default=Path("outputs_low_latency/models/neural_fusion_100ms.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_aec_finetune"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def add_echo(samples: List[Dict[str, object]], sample_rate: int) -> List[Dict[str, object]]:
    output = []
    for index, sample in enumerate(samples):
        far = np.asarray(samples[(index + 1) % len(samples)]["dry_clean"], dtype=np.float64)
        echo = echo_path(far, sample_rate, delay_ms=80.0, decay=0.35)
        air_echo = np.asarray(sample["air"], dtype=np.float64) + 0.5 * echo
        aec = apply_aec(
            far, air_echo, sample_rate, vpu=np.asarray(sample["vpu"], dtype=np.float64),
            filter_ms=256.0, mu=0.2,
        )
        item = dict(sample)
        item["air"] = np.asarray(aec["output"], dtype=np.float32)
        item["echo"] = echo.astype(np.float32)
        item["far_end"] = far.astype(np.float32)
        output.append(item)
    return output


def load_model(path: Path, device: torch.device) -> tuple[FusionNet, SimConfig, StreamingConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    streaming = StreamingConfig(**checkpoint.get("streaming", {}))
    model = FusionNet(in_channels=2, mask_max=config.mask_max).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config, streaming


def summarize(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    groups = {"overall": rows, "echo": [row for row in rows if row["condition"] == "echo"], "no_echo": [row for row in rows if row["condition"] == "no_echo"]}
    summary = {}
    for name, subset in groups.items():
        summary[name] = {}
        for method in ("baseline", "finetuned"):
            for metric in ("si_snr", "stoi", "pesq"):
                values = np.asarray([row[f"{method}_{metric}"] for row in subset], dtype=np.float64)
                finite = values[np.isfinite(values)]
                summary[name][f"{method}_{metric}"] = float(np.mean(finite)) if finite.size else float("nan")
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SimConfig(duration=3.0, seed=args.seed)
    streaming = StreamingConfig(chunk_ms=20.0, history_ms=200.0, lookahead_ms=80.0)
    samples = generate_dataset(
        config, cache_dir=PROJECT_ROOT / "assets", utterance_count=50,
        noise_realizations=2, randomize_physics=True,
    )
    train, validation, test = split_samples_by_voice(samples, seed=args.seed)
    split_voices = {
        "train": sorted({str(sample["source_voice"]) for sample in train}),
        "validation": sorted({str(sample["source_voice"]) for sample in validation}),
        "test": sorted({str(sample["source_voice"]) for sample in test}),
    }
    train_echo = add_echo(train, config.sample_rate)
    validation_echo = add_echo(validation, config.sample_rate)
    test_echo = add_echo(test, config.sample_rate)
    print(f"device={device} train={len(train)}+{len(train_echo)} validation={len(validation)}+{len(validation_echo)} test={len(test)}+{len(test_echo)}", flush=True)

    checkpoint = torch.load(args.base_model, map_location="cpu", weights_only=False)
    if checkpoint.get("split_method") not in (None, "deterministic_voice_hash_ranking"):
        raise ValueError("base model uses an incompatible data split")
    if checkpoint.get("split_voices") and checkpoint["split_voices"] != split_voices:
        raise ValueError("base model uses a different voice split")
    if "split_method" not in checkpoint:
        print("warning: base checkpoint has no voice-split metadata", file=sys.stderr)
    model = train_model(
        train + train_echo, config, use_vpu=True, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        seed=args.seed, device=device, validation_samples=validation + validation_echo,
        patience=5, initial_state=checkpoint["state_dict"],
        checkpoint_path=args.output_dir / "checkpoints/latest.pt", streaming=streaming,
    )
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "config": asdict(config), "streaming": asdict(streaming),
        "best_validation_si_snr": model.best_validation_si_snr, "best_epoch": model.best_epoch,
        "history": model.history, "base_model": str(args.base_model),
        "split_method": "deterministic_voice_hash_ranking",
        "split_voices": split_voices,
    }, model_dir / "neural_fusion_100ms_aec.pt")

    baseline, baseline_config, baseline_streaming = load_model(args.base_model, device)
    rows = []
    for condition, subset in (("no_echo", test), ("echo", test_echo)):
        for sample in subset:
            air = np.asarray(sample["air"], dtype=np.float64)
            vpu = np.asarray(sample["vpu"], dtype=np.float64)
            clean = np.asarray(sample["clean"], dtype=np.float64)
            row = {"name": str(sample["name"]), "condition": condition, "noise_type": str(sample["noise_type"]), "snr_db": float(sample["snr_db"])}
            for method, current, current_config, current_streaming in (
                ("baseline", baseline, baseline_config, baseline_streaming),
                ("finetuned", model, config, streaming),
            ):
                output = apply_neural_fusion_streaming(
                    air, vpu, current, current_config, device=device,
                    chunk_ms=current_streaming.chunk_ms, lookahead_ms=current_streaming.lookahead_ms,
                    history_ms=current_streaming.history_ms,
                )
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
        "device": str(device), "base_model": str(args.base_model), "train_samples": len(train + train_echo),
        "validation_samples": len(validation + validation_echo), "test_samples": len(rows),
        "split_method": "deterministic_voice_hash_ranking",
        "split_voices": split_voices,
        "streaming": asdict(streaming), "best_epoch": model.best_epoch,
        "best_validation_si_snr": model.best_validation_si_snr,
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
