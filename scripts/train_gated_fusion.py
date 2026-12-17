import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.architectures import ComplexMaskNet, DeepFilterLiteNet, apply_spectral_model_streaming
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import evaluate_outputs, si_snr, write_metrics
from vpu_fusion.gating import (
    GateExampleDataset,
    GatedFusionModel,
    GatedWindowDataset,
    GateNet,
    apply_gated_fusion_streaming,
)
from vpu_fusion.model import FusionNet, _istft_torch, _stft_torch, apply_neural_fusion, apply_neural_fusion_streaming
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset
from vpu_fusion.train import si_snr_per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate three-expert gated VPU fusion.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_gated_fusion"))
    parser.add_argument("--fusion-model", type=Path, default=Path("outputs_low_latency/models/neural_fusion_100ms.pt"))
    parser.add_argument("--fusion-architecture", choices=("real_mask", "complex_mask", "deep_filter_lite"), default="real_mask")
    parser.add_argument("--air-only-model", type=Path, default=Path("outputs_final/models/neural_no_vpu.pt"))
    parser.add_argument("--epochs-gate", type=int, default=20)
    parser.add_argument("--epochs-finetune", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument("--fusion-floor", type=float, default=0.0)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    return parser.parse_args()


def load_fusion(path: Path, device: torch.device, architecture: str = "real_mask") -> tuple[nn.Module, SimConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    if architecture == "real_mask":
        model = FusionNet(in_channels=2, mask_max=config.mask_max)
    elif architecture == "complex_mask":
        model = ComplexMaskNet(in_channels=2, hidden_channels=16)
    else:
        model = DeepFilterLiteNet(in_channels=2, hidden_channels=16, taps=3, max_frequency_hz=4000.0)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model.to(device), config


def load_air_only(path: Path, device: torch.device) -> tuple[FusionNet, SimConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    model = FusionNet(in_channels=1, mask_max=config.mask_max).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def train_gate(
    train_samples: List[Dict[str, object]],
    validation_samples: List[Dict[str, object]],
    fusion_model: nn.Module,
    air_only_model: FusionNet,
    config: SimConfig,
    streaming: StreamingConfig,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    fusion_architecture: str = "real_mask",
) -> GateNet:
    train_dataset = GateExampleDataset(
        train_samples, fusion_model, air_only_model, config, streaming, device,
        fusion_architecture=fusion_architecture,
    )
    validation_dataset = GateExampleDataset(
        validation_samples, fusion_model, air_only_model, config, streaming, device,
        fusion_architecture=fusion_architecture,
    )
    features = np.stack([item["features"].numpy() for item in train_dataset])
    mean = features.mean(axis=0)
    std = features.std(axis=0) + 1e-6
    gate = GateNet().to(device)
    gate.set_normalization(mean, std)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.Adam(gate.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    history = []
    labels = np.bincount(np.asarray(train_dataset.labels), minlength=3)
    print(f"gate_labels={labels.tolist()} examples={len(train_dataset)}", flush=True)
    for epoch in range(epochs):
        gate.train()
        total_loss = 0.0
        count = 0
        for batch in train_loader:
            features_batch = batch["features"].to(device)
            labels_batch = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(gate(features_batch), labels_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(features_batch)
            count += len(features_batch)
        gate.eval()
        correct = 0
        with torch.no_grad():
            for batch in validation_loader:
                predictions = gate(batch["features"].to(device)).argmax(dim=-1)
                correct += int((predictions == batch["label"].to(device)).sum())
        accuracy = correct / max(1, len(validation_dataset))
        history.append({"epoch": epoch + 1, "loss": total_loss / max(1, count), "validation_accuracy": accuracy})
        print(f"gate_epoch={epoch + 1} loss={total_loss / max(1, count):.4f} val_acc={accuracy:.4f}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in gate.state_dict().items()}
    if best_state is not None:
        gate.load_state_dict(best_state)
    gate.history = history
    gate.best_validation_accuracy = best_accuracy
    return gate


def gate_loss(result: Dict[str, torch.Tensor], clean: torch.Tensor, config: SimConfig) -> torch.Tensor:
    estimate = result["output"]
    estimate_si = si_snr_per_sample(estimate, clean)
    raw_si = si_snr_per_sample(result["raw"], clean)
    estimate_spectrum = _stft_torch(estimate, config)
    clean_spectrum = _stft_torch(clean, config)
    spectral = torch.mean(torch.abs(estimate_spectrum - clean_spectrum) ** 2, dim=(-2, -1))
    regression = torch.relu(raw_si - estimate_si)
    hard = regression.detach()
    threshold = torch.quantile(hard, 0.75)
    hard_weight = 1.0 + 2.0 * (hard >= threshold).float()
    loss = torch.mean(hard_weight * (-estimate_si + 0.2 * spectral + 0.5 * regression))
    expert_scores = torch.stack([
        raw_si,
        si_snr_per_sample(result["air_only"], clean),
        si_snr_per_sample(result["fusion"], clean),
    ], dim=-1)
    oracle = expert_scores.argmax(dim=-1)
    loss = loss + 0.1 * nn.functional.cross_entropy(result["weights"], oracle)
    entropy = -torch.sum(result["weights"] * torch.log(result["weights"] + 1e-8), dim=-1).mean()
    return loss + 0.01 * entropy


@torch.no_grad()
def validation_score(model: GatedFusionModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        result = model(batch["air"], batch["vpu"], batch["target_start"], batch["target_length"])
        start = int(batch["target_start"][0].item())
        length = int(batch["target_length"][0].item())
        clean = batch["clean"][..., start:start + length]
        total += float(si_snr_per_sample(result["output"], clean).mean()) * clean.shape[0]
        count += clean.shape[0]
    return total / max(1, count)


def finetune_gated(
    train_samples: List[Dict[str, object]],
    validation_samples: List[Dict[str, object]],
    fusion_model: FusionNet,
    air_only_model: FusionNet,
    gate: GateNet,
    config: SimConfig,
    streaming: StreamingConfig,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> GatedFusionModel:
    train_dataset = GatedWindowDataset(train_samples, config, streaming, seed=seed)
    validation_dataset = GatedWindowDataset(validation_samples, config, streaming, seed=seed + 1)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    model = GatedFusionModel(fusion_model, air_only_model, gate, config).to(device)
    optimizer = torch.optim.Adam([
        {"params": gate.parameters(), "lr": 1e-3},
        {"params": fusion_model.parameters(), "lr": 1e-4},
        {"params": air_only_model.parameters(), "lr": 1e-4},
    ])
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
            result = model(batch["air"], batch["vpu"], batch["target_start"], batch["target_length"])
            start = int(batch["target_start"][0].item())
            length = int(batch["target_length"][0].item())
            clean = batch["clean"][..., start:start + length]
            loss = gate_loss(result, clean, config)
            high_snr = batch["snr_db"] >= 15.0
            if torch.any(high_snr):
                consistency = torch.mean((result["fusion"][high_snr] - result["air_only"][high_snr]) ** 2)
                loss = loss + 0.2 * consistency
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * clean.shape[0]
            count += clean.shape[0]
        score = validation_score(model, validation_loader, device)
        history.append({"epoch": epoch + 1, "loss": total_loss / max(1, count), "validation_si_snr": score})
        print(f"finetune_epoch={epoch + 1} loss={total_loss / max(1, count):.4f} val_si={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.history = history
    model.best_validation_si_snr = best_score
    model.eval()
    return model


def summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    methods = ["raw_air", "air_only", "fusion", "gated"]
    summary: Dict[str, object] = {}
    groups = {"overall": rows}
    groups.update({str(snr): [row for row in rows if float(row["snr_db"]) == snr] for snr in (0.0, 10.0, 20.0)})
    groups.update({str(noise): [row for row in rows if row["noise_type"] == noise] for noise in ("wind", "traffic", "chatter")})
    for name, subset in groups.items():
        summary[name] = {}
        for method in methods:
            values = np.asarray([row[f"{method}_si_snr"] for row in subset], dtype=np.float64)
            summary[name][method] = {
                "si_snr": float(values.mean()),
                "stoi": float(np.mean([row[f"{method}_stoi"] for row in subset])),
                "pesq": float(np.mean([row[f"{method}_pesq"] for row in subset])),
            }
        summary[name]["gated_worse_raw"] = sum(row["gated_si_snr"] < row["raw_air_si_snr"] for row in subset)
        summary[name]["gated_worse_air_only"] = sum(row["gated_si_snr"] < row["air_only_si_snr"] for row in subset)
        summary[name]["samples"] = len(subset)
    return summary


def evaluate(
    samples: List[Dict[str, object]],
    fusion_model: nn.Module,
    air_only_model: FusionNet,
    gate: GateNet,
    fusion_config: SimConfig,
    air_only_config: SimConfig,
    streaming: StreamingConfig,
    device: torch.device,
    output_dir: Path,
    fusion_architecture: str = "real_mask",
    fusion_floor: float = 0.0,
    gate_temperature: float = 1.0,
) -> None:
    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    for index, sample in enumerate(samples, 1):
        air = np.asarray(sample["air"], dtype=np.float64)
        vpu = np.asarray(sample["vpu"], dtype=np.float64)
        name = str(sample["name"])
        outputs[name] = {
            "raw_air": air,
            "air_only": apply_neural_fusion(air, None, air_only_model, air_only_config, device=device),
            "fusion": (
                apply_neural_fusion_streaming(
                    air, vpu, fusion_model, fusion_config, device=device,
                    chunk_ms=streaming.chunk_ms,
                    lookahead_ms=streaming.lookahead_ms,
                    history_ms=streaming.history_ms,
                )
                if fusion_architecture == "real_mask"
                else apply_spectral_model_streaming(
                    air, vpu, fusion_model, fusion_architecture, fusion_config, streaming, device=device,
                )
            ),
            "gated": apply_gated_fusion_streaming(
                air, vpu, fusion_model, air_only_model, gate, fusion_config, streaming, device=device,
                fusion_architecture=fusion_architecture,
                fusion_floor=fusion_floor,
                gate_temperature=gate_temperature,
            ),
        }
        if index % 30 == 0:
            print(f"evaluated={index}/{len(samples)}", flush=True)
    rows = evaluate_outputs(samples, outputs, fusion_config)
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
    fusion_model, fusion_config = load_fusion(args.fusion_model, device, args.fusion_architecture)
    air_only_model, air_only_config = load_air_only(args.air_only_model, device)
    if args.fusion_architecture != "real_mask" and not args.skip_finetune:
        raise ValueError("use --skip-finetune for spectral fusion experts")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "fusion_architecture": args.fusion_architecture,
        "fusion_floor": args.fusion_floor,
        "gate_temperature": args.gate_temperature,
        "smooth_blocks": 5,
    }
    (args.output_dir / "policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.gate_checkpoint is not None:
        gate_checkpoint = torch.load(args.gate_checkpoint, map_location=device, weights_only=False)
        gate = GateNet().to(device)
        gate.load_state_dict(gate_checkpoint["state_dict"])
        gate.eval()
    else:
        gate = train_gate(
            train_samples, validation_samples, fusion_model, air_only_model,
            fusion_config, streaming, device, args.epochs_gate, args.batch_size, args.seed,
            fusion_architecture=args.fusion_architecture,
        )
        torch.save({
            "state_dict": gate.state_dict(),
            "history": gate.history,
            "best_validation_accuracy": gate.best_validation_accuracy,
            "feature_mean": gate.feature_mean.cpu().numpy(),
            "feature_std": gate.feature_std.cpu().numpy(),
        }, args.output_dir / "gate.pt")

    torch.save({
        "stage": "frozen_experts",
        "fusion_architecture": args.fusion_architecture,
        "fusion_floor": args.fusion_floor,
        "gate_temperature": args.gate_temperature,
        "fusion_state_dict": fusion_model.state_dict(),
        "air_only_state_dict": air_only_model.state_dict(),
        "gate_state_dict": gate.state_dict(),
        "config": asdict(fusion_config),
        "streaming": asdict(streaming),
        "gate_history": getattr(gate, "history", []),
        "split_method": "deterministic_voice_hash_ranking",
    }, args.output_dir / "gated_fusion_frozen.pt")

    model = None
    if not args.skip_finetune:
        model = finetune_gated(
            train_samples, validation_samples, fusion_model, air_only_model,
            gate, fusion_config, streaming, device, args.epochs_finetune, args.batch_size, args.seed,
        )
        torch.save({
            "stage": "finetuned",
            "state_dict": model.state_dict(),
            "fusion_state_dict": model.fusion_model.state_dict(),
            "air_only_state_dict": model.air_only_model.state_dict(),
            "gate_state_dict": model.gate.state_dict(),
            "config": asdict(fusion_config),
            "streaming": asdict(streaming),
            "history": model.history,
            "best_validation_si_snr": model.best_validation_si_snr,
            "split_method": "deterministic_voice_hash_ranking",
        }, args.output_dir / "gated_fusion.pt")

    if not args.skip_evaluation:
        evaluate(
            test_samples, fusion_model, air_only_model, gate,
            fusion_config, air_only_config, streaming, device, args.output_dir / "frozen",
            fusion_architecture=args.fusion_architecture,
            fusion_floor=args.fusion_floor,
            gate_temperature=args.gate_temperature,
        )
        if model is not None:
            evaluate(
                test_samples, model.fusion_model, model.air_only_model, model.gate,
                fusion_config, air_only_config, streaming, device, args.output_dir / "finetuned",
            )


if __name__ == "__main__":
    main()
