import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig
from vpu_fusion.synthesize import generate_dataset
from vpu_fusion.train import train_model
from vpu_fusion.vibravox import VibravoxDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pretrain", "finetune", "all"), default="all")
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT_ROOT / "data_vibravox" / "prepared_capped")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_real")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--finetune-learning-rate", type=float, default=1e-4)
    parser.add_argument("--bone-attenuation-db", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-vpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-bone-selection", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _collate(items):
    return {key: torch.stack([item[key] for item in items]) for key in ("air", "clean", "vpu") if key in items[0]}


def _loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=_collate)


def _save_checkpoint(path: Path, model, config: SimConfig, args: argparse.Namespace, extra: dict, use_vpu: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": asdict(config),
        "history": model.history,
        "best_epoch": model.best_epoch,
        "best_validation_si_snr": model.best_validation_si_snr,
        "use_vpu": use_vpu,
        "seed": args.seed,
        **extra,
    }, path)


def _select_bone_attenuation(args, config, device) -> float:
    selection_path = args.output_dir / "bone_attenuation_selection.json"
    if selection_path.exists():
        with selection_path.open(encoding="utf-8") as handle:
            selected = float(json.load(handle)["selected_db"])
        print(f"bone_attenuation={selected} dB (cached validation selection)", flush=True)
        return selected
    candidates = (0.0, 6.0, 12.0)
    scores = {}
    for candidate in candidates:
        train_data = VibravoxDataset(args.prepared_dir, "train", duration_samples=int(config.sample_rate * config.duration), seed=args.seed, use_vpu=True, bone_attenuation_db=candidate)
        validation_data = VibravoxDataset(args.prepared_dir, "validation", duration_samples=int(config.sample_rate * config.duration), seed=args.seed + 1, use_vpu=True, bone_attenuation_db=candidate)
        try:
            train_data.records = train_data.records[:1024]
            validation_data.records = validation_data.records[:512]
            model = train_model(train_data, config, use_vpu=True, epochs=2, batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed, device=device, validation_samples=validation_data, patience=2)
            scores[str(candidate)] = float(model.best_validation_si_snr)
            print(f"bone_candidate={candidate} dB validation={model.best_validation_si_snr:.4f}", flush=True)
        finally:
            train_data.close()
            validation_data.close()
    selected = max(candidates, key=lambda value: scores[str(value)])
    with selection_path.open("w", encoding="utf-8") as handle:
        json.dump({"selected_db": selected, "candidates_db": list(candidates), "validation_si_snr": scores, "selection_split": "validation", "train_limit": 1024, "validation_limit": 512, "epochs": 2}, handle, indent=2)
    print(f"bone_attenuation={selected} dB selected on validation", flush=True)
    return selected


def _pretrain(args, config, device, use_vpu: bool) -> Path:
    if use_vpu and not args.skip_bone_selection:
        args.bone_attenuation_db = _select_bone_attenuation(args, config, device)
    name = "real_pretrain_no_vpu" if not use_vpu else "real_pretrain"
    train_data = VibravoxDataset(args.prepared_dir, "train", duration_samples=int(config.sample_rate * config.duration), seed=args.seed, use_vpu=use_vpu, bone_attenuation_db=args.bone_attenuation_db)
    validation_data = VibravoxDataset(args.prepared_dir, "validation", duration_samples=int(config.sample_rate * config.duration), seed=args.seed + 1, use_vpu=use_vpu, bone_attenuation_db=args.bone_attenuation_db)
    try:
        if args.limit:
            train_data.records = train_data.records[: args.limit]
            validation_data.records = validation_data.records[: args.limit]
        print(f"pretrain {name}: train={len(train_data)} validation={len(validation_data)}", flush=True)
        path = args.output_dir / "models" / f"{name}.pt"
        latest = args.output_dir / "models" / f"{name}_latest.pt"
        resume_state = torch.load(latest, map_location="cpu", weights_only=False) if args.resume and latest.exists() else None
        model = train_model(
            train_data, config, use_vpu=use_vpu, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, seed=args.seed + (0 if use_vpu else 1), device=device,
            validation_samples=validation_data, patience=10, checkpoint_path=latest, resume_state=resume_state,
        )
        _save_checkpoint(path, model, config, args, {"stage": "vibravox_pretrain", "prepared_dir": str(args.prepared_dir), "bone_attenuation_db": args.bone_attenuation_db}, use_vpu)
        print(f"saved={path} best_epoch={model.best_epoch} validation={model.best_validation_si_snr:.4f}", flush=True)
        return path
    finally:
        train_data.close()
        validation_data.close()


def _synthetic_splits(config: SimConfig):
    samples = generate_dataset(config, cache_dir=PROJECT_ROOT / "assets", utterance_count=50, noise_realizations=2, randomize_physics=True)
    hashes = sorted({hashlib.sha256(np.asarray(sample["dry_clean"], dtype=np.float64).tobytes()).hexdigest() for sample in samples})
    validation_count = len(hashes) // 5
    test_count = len(hashes) // 5
    train_count = len(hashes) - validation_count - test_count
    groups = (set(hashes[:train_count]), set(hashes[train_count : train_count + validation_count]), set(hashes[train_count + validation_count :]))
    return [[sample for sample in samples if hashlib.sha256(np.asarray(sample["dry_clean"], dtype=np.float64).tobytes()).hexdigest() in group] for group in groups]


def _finetune(args, config, device) -> Path:
    checkpoint_path = args.init_checkpoint or args.output_dir / "models" / "real_pretrain.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    train_samples, validation_samples, _ = _synthetic_splits(config)
    print(f"finetune: train={len(train_samples)} validation={len(validation_samples)} init={checkpoint_path}", flush=True)
    path = args.output_dir / "models" / "real_pretrain_synthetic_finetune.pt"
    latest = args.output_dir / "models" / "real_pretrain_synthetic_finetune_latest.pt"
    resume_state = torch.load(latest, map_location=device, weights_only=False) if args.resume and latest.exists() else None
    model = train_model(
        train_samples, config, use_vpu=True, epochs=args.finetune_epochs, batch_size=args.batch_size,
        learning_rate=args.finetune_learning_rate, seed=args.seed + 2, device=device,
        validation_samples=validation_samples, patience=10, initial_state=checkpoint["state_dict"],
        checkpoint_path=latest, resume_state=resume_state,
    )
    _save_checkpoint(path, model, config, args, {"stage": "synthetic_finetune", "initialized_from": str(checkpoint_path)}, True)
    print(f"saved={path} best_epoch={model.best_epoch} validation={model.best_validation_si_snr:.4f}", flush=True)
    return path


def main() -> None:
    args = parse_args()
    if args.mode in ("finetune", "all") and args.no_vpu:
        raise ValueError("--no-vpu applies to pretrain mode only")
    config = SimConfig(duration=3.0, seed=args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("pretrain", "all"):
        _pretrain(args, config, device, use_vpu=not args.no_vpu)
        if args.mode == "pretrain":
            return
        _pretrain(args, config, device, use_vpu=False)
    if args.mode in ("finetune", "all"):
        _finetune(args, config, device)


if __name__ == "__main__":
    main()
