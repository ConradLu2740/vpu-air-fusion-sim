import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig
from vpu_fusion.evaluate import evaluate_outputs, print_metrics, print_summary, write_metrics
from vpu_fusion.model import apply_neural_fusion
from vpu_fusion.rules import denoise_air_only, rule_fusion
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset, save_sample
from vpu_fusion.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--snr", type=float, nargs="+", default=[0.0, 10.0, 20.0])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--utterances", type=int, default=50)
    parser.add_argument("--noise-realizations", type=int, default=2)
    parser.add_argument("--input-wav", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration < 0.1:
        parser.error("--duration must be finite and at least 0.1 seconds")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.snr or any(not math.isfinite(value) for value in args.snr):
        parser.error("--snr must contain finite values")
    if len(set(args.snr)) != len(args.snr):
        parser.error("--snr values must be unique")
    if args.input_wav and len(args.input_wav) < 3:
        parser.error("--input-wav requires at least three utterances for train/validation/test")
    if not args.input_wav and args.utterances < 3:
        parser.error("--utterances must be at least three")
    if args.noise_realizations < 1:
        parser.error("--noise-realizations must be positive")
    return args


def _source_hash(sample: Dict[str, object]) -> str:
    audio = np.asarray(sample["dry_clean"], dtype=np.float64)
    return hashlib.sha256(audio.tobytes()).hexdigest()


def _write_inventory(splits: Dict[str, List[Dict[str, object]]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for split_name, subset in splits.items():
            for sample in subset:
                record = {
                    "name": sample["name"],
                    "utterance_id": sample["utterance_id"],
                    "realization_id": sample["realization_id"],
                    "source_voice": sample["source_voice"],
                    "source_language": sample["source_language"],
                    "source_rate": sample["source_rate"],
                    "noise_type": sample["noise_type"],
                    "snr_db": sample["snr_db"],
                    "physics": sample["physics"],
                    "split": split_name,
                    "source_hash": _source_hash(sample),
                    "target_semantics": "clean=air_clean; dry_clean=source_utterance",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _outputs_for(
    samples: List[Dict[str, object]],
    config: SimConfig,
    neural_model: torch.nn.Module,
    neural_no_vpu_model: torch.nn.Module,
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    for sample in samples:
        name = str(sample["name"])
        air = np.asarray(sample["air"])
        vpu = np.asarray(sample["vpu"])
        rule_output, _ = rule_fusion(air, vpu, config)
        outputs[name] = {
            "raw_air": air,
            "air_only": denoise_air_only(air, config),
            "rule": rule_output,
            "neural": apply_neural_fusion(air, vpu, neural_model, config, device=device),
            "neural_no_vpu": apply_neural_fusion(air, None, neural_no_vpu_model, config, device=device),
        }
    return outputs


def main() -> None:
    args = parse_args()
    config = SimConfig(
        duration=args.duration,
        snr_levels=tuple(args.snr),
        seed=args.seed,
    )
    output_dir: Path = args.output_dir
    data_dir = output_dir / "data"
    audio_dir = output_dir / "audio"
    model_dir = output_dir / "models"
    validation_dir = output_dir / "validation"
    for path in (data_dir, audio_dir, model_dir, validation_dir):
        path.mkdir(parents=True, exist_ok=True)

    cache_dir = PROJECT_ROOT / "assets"
    samples = generate_dataset(
        config,
        input_wavs=args.input_wav,
        cache_dir=cache_dir,
        utterance_count=args.utterances,
        noise_realizations=args.noise_realizations,
        randomize_physics=True,
    )
    utterance_count = len({int(sample["utterance_id"]) for sample in samples})
    train_samples, validation_samples, test_samples = split_samples_by_voice(samples, seed=args.seed)
    splits = {"train": train_samples, "validation": validation_samples, "test": test_samples}
    split_hashes = {name: {_source_hash(sample) for sample in subset} for name, subset in splits.items()}
    if split_hashes["train"] & split_hashes["validation"] or split_hashes["train"] & split_hashes["test"]:
        raise RuntimeError("source utterance leakage between train and validation/test")
    if split_hashes["validation"] & split_hashes["test"]:
        raise RuntimeError("source utterance leakage between validation and test")
    split_voices = {name: sorted({str(sample["source_voice"]) for sample in subset}) for name, subset in splits.items()}
    if len({sample["source_voice"] for sample in samples}) > 1:
        if set(split_voices["train"]) & set(split_voices["validation"]) or set(split_voices["train"]) & set(split_voices["test"]):
            raise RuntimeError("source voice leakage between train and validation/test")
        if set(split_voices["validation"]) & set(split_voices["test"]):
            raise RuntimeError("source voice leakage between validation and test")
    split_method = "deterministic_voice_hash_ranking" if len({sample["source_voice"] for sample in samples}) > 1 else "deterministic_source_hash_ranking"
    _write_inventory(splits, output_dir / "inventory.jsonl")
    for sample in test_samples:
        save_sample(sample, data_dir, config.sample_rate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(f"split=train:{len(train_samples)}/validation:{len(validation_samples)}/test:{len(test_samples)}")
    print("training neural fusion with VPU")
    neural_model = train_model(
        train_samples,
        config,
        use_vpu=True,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
        validation_samples=validation_samples,
        patience=10,
    )
    print("training air-only neural baseline")
    neural_no_vpu_model = train_model(
        train_samples,
        config,
        use_vpu=False,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed + 1,
        device=device,
        validation_samples=validation_samples,
        patience=10,
    )
    torch.save(
        {
            "state_dict": neural_model.state_dict(),
            "config": asdict(config),
            "seed": args.seed,
            "use_vpu": True,
            "best_validation_si_snr": neural_model.best_validation_si_snr,
            "split_method": split_method,
            "split_voices": split_voices,
        },
        model_dir / "neural_fusion.pt",
    )
    torch.save(
        {
            "state_dict": neural_no_vpu_model.state_dict(),
            "config": asdict(config),
            "seed": args.seed + 1,
            "use_vpu": False,
            "best_validation_si_snr": neural_no_vpu_model.best_validation_si_snr,
            "split_method": split_method,
            "split_voices": split_voices,
        },
        model_dir / "neural_no_vpu.pt",
    )

    validation_outputs = _outputs_for(validation_samples, config, neural_model, neural_no_vpu_model, device)
    test_outputs = _outputs_for(test_samples, config, neural_model, neural_no_vpu_model, device)
    validation_rows = evaluate_outputs(validation_samples, validation_outputs, config)
    test_rows = evaluate_outputs(test_samples, test_outputs, config)
    write_metrics(validation_rows, validation_dir)
    write_metrics(test_rows, output_dir)

    for name, estimates in test_outputs.items():
        for method, estimate in estimates.items():
            sf.write(audio_dir / f"{name}_{method}.wav", estimate, config.sample_rate)

    manifest = {
        "config": asdict(config),
        "seed": args.seed,
        "device": str(device),
        "utterance_count": utterance_count,
        "split_method": split_method,
        "split_voices": split_voices,
        "noise_realizations": args.noise_realizations,
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "test_samples": len(test_samples),
        "inventory": "inventory.jsonl",
        "target_semantics": "clean=air_clean; dry_clean=source_utterance",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print("test_metrics")
    print_metrics(test_rows)
    print_summary(test_rows)
    print(f"outputs={output_dir.resolve()}")


if __name__ == "__main__":
    main()
