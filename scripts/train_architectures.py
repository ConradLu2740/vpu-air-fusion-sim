import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.architectures import ComplexMaskNet, DeepFilterLiteNet, apply_model_spectrum, apply_spectral_model_streaming
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import evaluate_outputs, write_metrics
from vpu_fusion.model import FusionNet, _features, _istft_torch, _stft_torch, apply_neural_fusion_streaming
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset
from vpu_fusion.train import FusionDataset, _target_slices, si_snr_per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train complex-mask or deep-filter Lite fusion models.")
    parser.add_argument("--architecture", choices=("complex_mask", "deep_filter_lite"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path, default=Path("outputs_low_latency/models/neural_fusion_100ms.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--warm-start", action="store_true")
    return parser.parse_args()


def build_model(architecture: str) -> nn.Module:
    if architecture == "complex_mask":
        return ComplexMaskNet(in_channels=2, hidden_channels=16)
    return DeepFilterLiteNet(in_channels=2, hidden_channels=16, taps=3, max_frequency_hz=4000.0)


def warm_start_from_baseline(model: nn.Module, architecture: str, checkpoint: Dict[str, object]) -> None:
    baseline = FusionNet(in_channels=2, mask_max=1.0)
    baseline.load_state_dict(checkpoint["state_dict"])
    source = baseline.state_dict()
    target = model.state_dict()
    if architecture == "complex_mask":
        for key in ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"):
            target[key].copy_(source[key])
        target["net.6.weight"][0].copy_(0.5 * source["net.6.weight"].squeeze(0))
        target["net.6.bias"][0].copy_(0.5 * source["net.6.bias"].squeeze(0) + 0.58)
        target["net.6.weight"][1].zero_()
        target["net.6.bias"][1].zero_()
    else:
        for key in ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"):
            target[key].copy_(source[key])
        target["gain_head.weight"].copy_(source["net.6.weight"])
        target["gain_head.bias"].copy_(source["net.6.bias"])
        target["filter_head.weight"].zero_()
        target["filter_head.bias"].zero_()
    model.load_state_dict(target)


def model_output(model: nn.Module, features: torch.Tensor, architecture: str) -> Dict[str, torch.Tensor] | torch.Tensor:
    return model(features)


def loss_for_batch(
    batch: Dict[str, torch.Tensor],
    model: nn.Module,
    architecture: str,
    config: SimConfig,
) -> torch.Tensor:
    air = batch["air"]
    clean = batch["clean"]
    vpu = batch["vpu"]
    air_spectrum = _stft_torch(air, config)
    clean_spectrum = _stft_torch(clean, config)
    vpu_spectrum = _stft_torch(vpu, config)
    output = model_output(model, _features(air_spectrum, vpu_spectrum), architecture)
    estimated_spectrum = apply_model_spectrum(air_spectrum, output, architecture, config)
    estimated = _istft_torch(estimated_spectrum, config, clean.shape[-1])
    wave_slice, spectrum_slice = _target_slices(batch, config)
    estimated_si = si_snr_per_sample(estimated[..., wave_slice], clean[..., wave_slice])
    raw_si = si_snr_per_sample(air[..., wave_slice], clean[..., wave_slice])
    spectral = torch.mean(
        torch.abs(estimated_spectrum[..., spectrum_slice] - clean_spectrum[..., spectrum_slice]) ** 2,
        dim=(-2, -1),
    )
    regression = torch.relu(raw_si - estimated_si)
    weights = batch.get("loss_weight", torch.ones_like(estimated_si))
    return torch.mean(weights * (-estimated_si + 0.2 * spectral + 0.5 * regression))


@torch.no_grad()
def validation_score(model: nn.Module, architecture: str, loader: DataLoader, config: SimConfig, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        air_spectrum = _stft_torch(batch["air"], config)
        vpu_spectrum = _stft_torch(batch["vpu"], config)
        output = model_output(model, _features(air_spectrum, vpu_spectrum), architecture)
        estimated_spectrum = apply_model_spectrum(air_spectrum, output, architecture, config)
        estimated = _istft_torch(estimated_spectrum, config, batch["clean"].shape[-1])
        wave_slice, _ = _target_slices(batch, config)
        score = si_snr_per_sample(estimated[..., wave_slice], batch["clean"][..., wave_slice]).mean()
        total += float(score) * batch["clean"].shape[0]
        count += batch["clean"].shape[0]
    return total / max(1, count)


def train(
    train_samples: List[Dict[str, object]],
    validation_samples: List[Dict[str, object]],
    architecture: str,
    config: SimConfig,
    streaming: StreamingConfig,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    checkpoint_path: Path,
    warm_start_checkpoint: Optional[Dict[str, object]] = None,
) -> nn.Module:
    train_dataset = FusionDataset(
        train_samples, use_vpu=True, sample_rate=config.sample_rate,
        streaming=streaming, seed=seed, random_chunks=True,
        gain_augmentation_db=config.gain_augmentation_db,
        vpu_dropout_prob=config.vpu_dropout_prob,
        high_snr_threshold_db=config.high_snr_threshold_db,
        high_snr_loss_weight=config.high_snr_loss_weight,
    )
    validation_dataset = FusionDataset(
        validation_samples, use_vpu=True, sample_rate=config.sample_rate,
        streaming=streaming, seed=seed + 1, random_chunks=False,
        gain_augmentation_db=0.0, vpu_dropout_prob=0.0,
        high_snr_threshold_db=config.high_snr_threshold_db,
        high_snr_loss_weight=1.0,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    model = build_model(architecture).to(device)
    if warm_start_checkpoint is not None:
        warm_start_from_baseline(model, architecture, warm_start_checkpoint)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_score = float("-inf")
    best_state = None
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        count = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = loss_for_batch(batch, model, architecture, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * batch["clean"].shape[0]
            count += batch["clean"].shape[0]
        score = validation_score(model, architecture, validation_loader, config, device)
        history.append({"epoch": epoch + 1, "loss": total_loss / max(1, count), "validation_si_snr": score})
        print(f"{architecture}_epoch={epoch + 1} loss={total_loss / max(1, count):.4f} val_si={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "architecture": architecture,
            "state_dict": model.state_dict(),
            "best_state": best_state,
            "best_validation_si_snr": best_score,
            "history": history,
            "config": asdict(config),
            "streaming": asdict(streaming),
        }, checkpoint_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.history = history
    model.best_validation_si_snr = best_score
    model.eval()
    return model


def summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    methods = ["raw_air", "baseline", "candidate"]
    summary: Dict[str, object] = {}
    groups = {"overall": rows}
    groups.update({str(snr): [row for row in rows if float(row["snr_db"]) == snr] for snr in (0.0, 10.0, 20.0)})
    groups.update({str(noise): [row for row in rows if row["noise_type"] == noise] for noise in ("wind", "traffic", "chatter")})
    for name, subset in groups.items():
        summary[name] = {}
        for method in methods:
            summary[name][method] = {
                "si_snr": float(np.mean([row[f"{method}_si_snr"] for row in subset])),
                "stoi": float(np.mean([row[f"{method}_stoi"] for row in subset])),
                "pesq": float(np.mean([row[f"{method}_pesq"] for row in subset])),
            }
        summary[name]["candidate_worse_raw"] = sum(row["candidate_si_snr"] < row["raw_air_si_snr"] for row in subset)
        summary[name]["candidate_worse_baseline"] = sum(row["candidate_si_snr"] < row["baseline_si_snr"] for row in subset)
        summary[name]["samples"] = len(subset)
    return summary


def evaluate(
    samples: List[Dict[str, object]],
    model: nn.Module,
    architecture: str,
    baseline: FusionNet,
    config: SimConfig,
    streaming: StreamingConfig,
    device: torch.device,
    output_dir: Path,
) -> None:
    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    for index, sample in enumerate(samples, 1):
        air = np.asarray(sample["air"], dtype=np.float64)
        vpu = np.asarray(sample["vpu"], dtype=np.float64)
        name = str(sample["name"])
        outputs[name] = {
            "raw_air": air,
            "baseline": apply_neural_fusion_streaming(
                air, vpu, baseline, config, device=device,
                chunk_ms=streaming.chunk_ms,
                lookahead_ms=streaming.lookahead_ms,
                history_ms=streaming.history_ms,
            ),
            "candidate": apply_spectral_model_streaming(air, vpu, model, architecture, config, streaming, device=device),
        }
        if index % 30 == 0:
            print(f"evaluated={index}/{len(samples)}", flush=True)
    rows = evaluate_outputs(samples, outputs, config)
    write_metrics(rows, output_dir)
    summary = summarize(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SimConfig(duration=3.0, seed=args.seed)
    streaming = StreamingConfig(chunk_ms=20.0, history_ms=200.0, lookahead_ms=80.0)
    samples = generate_dataset(
        config, cache_dir=PROJECT_ROOT / "assets", utterance_count=50,
        noise_realizations=2, randomize_physics=True,
    )
    train_samples, validation_samples, test_samples = split_samples_by_voice(samples, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_checkpoint = torch.load(args.baseline_model, map_location=device, weights_only=False)
    model = train(
        train_samples, validation_samples, args.architecture, config, streaming,
        device, args.epochs, args.batch_size, args.seed,
        args.output_dir / "latest.pt",
        warm_start_checkpoint=baseline_checkpoint if args.warm_start else None,
    )
    torch.save({
        "architecture": args.architecture,
        "state_dict": model.state_dict(),
        "config": asdict(config),
        "streaming": asdict(streaming),
        "history": model.history,
        "best_validation_si_snr": max(row["validation_si_snr"] for row in model.history),
        "warm_start": args.warm_start,
        "split_method": "deterministic_voice_hash_ranking",
    }, args.output_dir / "model.pt")
    if not args.skip_evaluation:
        baseline_config = SimConfig(**baseline_checkpoint.get("config", {}))
        baseline = FusionNet(in_channels=2, mask_max=baseline_config.mask_max).to(device)
        baseline.load_state_dict(baseline_checkpoint["state_dict"])
        baseline.eval()
        evaluate(test_samples, model, args.architecture, baseline, config, streaming, device, args.output_dir)


if __name__ == "__main__":
    main()
