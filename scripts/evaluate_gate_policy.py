import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.architectures import DeepFilterLiteNet
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import si_snr
from vpu_fusion.gating import GateNet, _apply_fusion_segment, compute_gate_features
from vpu_fusion.model import FusionNet, apply_neural_fusion
from vpu_fusion.splits import split_samples_by_voice
from vpu_fusion.synthesize import generate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search fusion-floor and gate-temperature policies.")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs_gated_deep_filter/gated_fusion_frozen.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_gated_deep_filter/policy_search"))
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.3, 0.15])
    parser.add_argument("--fusion-floors", type=float, nargs="+", default=[0.0, 0.5, 0.8, 0.9, 0.95])
    return parser.parse_args()


def load_models(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint["config"])
    streaming = StreamingConfig(**checkpoint["streaming"])
    architecture = checkpoint.get("fusion_architecture", "deep_filter_lite")
    if architecture == "deep_filter_lite":
        fusion = DeepFilterLiteNet(hidden_channels=16, taps=3, max_frequency_hz=4000.0).eval()
    elif architecture == "complex_mask":
        from vpu_fusion.architectures import ComplexMaskNet
        fusion = ComplexMaskNet().eval()
    else:
        fusion = FusionNet(in_channels=2, mask_max=config.mask_max).eval()
    air_only = FusionNet(in_channels=1, mask_max=config.mask_max).eval()
    gate = GateNet().eval()
    fusion.load_state_dict(checkpoint["fusion_state_dict"])
    air_only.load_state_dict(checkpoint["air_only_state_dict"])
    gate.load_state_dict(checkpoint["gate_state_dict"])
    return checkpoint, config, streaming, architecture, fusion, air_only, gate


def cache_blocks(
    air: np.ndarray,
    vpu: np.ndarray,
    fusion: torch.nn.Module,
    air_only: FusionNet,
    gate: GateNet,
    architecture: str,
    config: SimConfig,
    streaming: StreamingConfig,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    chunk = max(1, int(config.sample_rate * streaming.chunk_ms / 1000.0))
    lookahead = max(0, int(config.sample_rate * streaming.lookahead_ms / 1000.0))
    history = min(len(air), max(0, int(config.sample_rate * streaming.history_ms / 1000.0)))
    air_buffer = np.zeros(history, dtype=np.float64)
    vpu_buffer = np.zeros(history, dtype=np.float64)
    blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def process(segment_air: np.ndarray, segment_vpu: np.ndarray, current_air: np.ndarray) -> None:
        fusion_output = _apply_fusion_segment(
            segment_air, segment_vpu, fusion, architecture, config, torch.device("cpu"),
        )
        air_only_output = apply_neural_fusion(segment_air, None, air_only, config, device=torch.device("cpu"))
        target_length = len(segment_air) - history
        features = compute_gate_features(segment_air, segment_vpu, air_only_output, fusion_output, history, target_length)
        with torch.no_grad():
            logits = gate.forward_logits(torch.from_numpy(features).unsqueeze(0)).squeeze(0).numpy()
        start = history
        current = len(current_air)
        blocks.append((
            segment_air[start:start + current].copy(),
            air_only_output[start:start + current].copy(),
            fusion_output[start:start + current].copy(),
            logits.astype(np.float64),
        ))

    for start in range(0, len(air), chunk):
        end = min(start + chunk, len(air))
        current = end - start
        air_buffer = np.concatenate((air_buffer, np.asarray(air[start:end], dtype=np.float64)))
        vpu_buffer = np.concatenate((vpu_buffer, np.asarray(vpu[start:end], dtype=np.float64)))
        if len(air_buffer) >= history + current + lookahead or end == len(air):
            target_length = history + current + lookahead
            if len(air_buffer) < target_length:
                pad = target_length - len(air_buffer)
                air_buffer = np.pad(air_buffer, (0, pad), mode="reflect")
                vpu_buffer = np.pad(vpu_buffer, (0, pad), mode="reflect")
            process(air_buffer, vpu_buffer, air_buffer[history:history + current])
            air_buffer = air_buffer[current:]
            vpu_buffer = vpu_buffer[current:]
    while len(blocks) * chunk < len(air):
        current = min(chunk, len(air) - len(blocks) * chunk)
        target_length = history + current + lookahead
        if len(air_buffer) < target_length:
            pad = target_length - len(air_buffer)
            air_buffer = np.pad(air_buffer, (0, pad), mode="reflect")
            vpu_buffer = np.pad(vpu_buffer, (0, pad), mode="reflect")
        process(air_buffer, vpu_buffer, air_buffer[history:history + current])
        air_buffer = air_buffer[current:]
        vpu_buffer = vpu_buffer[current:]
    return blocks


def apply_policy(
    blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    length: int,
    temperature: float,
    fusion_floor: float,
    smooth_blocks: int = 5,
) -> np.ndarray:
    output = np.zeros(length, dtype=np.float64)
    history: deque = deque(maxlen=smooth_blocks)
    position = 0
    for raw, air_only, fusion, logits in blocks:
        weights = np.exp((logits - logits.max()) / temperature)
        weights /= weights.sum()
        if fusion_floor > 0.0:
            fusion_weight = max(float(weights[2]), fusion_floor)
            other = weights[:2] / max(float(weights[:2].sum()), 1e-8) * (1.0 - fusion_weight)
            weights = np.concatenate((other, [fusion_weight]))
        history.append(weights)
        smoothed = np.mean(history, axis=0)
        current = len(raw)
        output[position:position + current] = smoothed[0] * raw + smoothed[1] * air_only + smoothed[2] * fusion
        position += current
    return output


def main() -> None:
    args = parse_args()
    _, config, streaming, architecture, fusion, air_only, gate = load_models(args.checkpoint)
    samples = generate_dataset(
        config, cache_dir=PROJECT_ROOT / "assets", utterance_count=50,
        noise_realizations=2, randomize_physics=True,
    )
    _, _, test_samples = split_samples_by_voice(samples, seed=42)
    policies = [(temperature, floor) for temperature in args.temperatures for floor in args.fusion_floors]
    scores: Dict[Tuple[float, float], Dict[str, List[float]]] = {
        policy: {"overall": [], "0.0": [], "10.0": [], "20.0": [], "fusion": [], "fusion_0.0": [], "fusion_10.0": [], "fusion_20.0": [], "raw": [], "worse_raw": [], "worse_fusion": []}
        for policy in policies
    }
    for index, sample in enumerate(test_samples, 1):
        air = np.asarray(sample["air"], dtype=np.float64)
        vpu = np.asarray(sample["vpu"], dtype=np.float64)
        clean = np.asarray(sample["clean"], dtype=np.float64)
        blocks = cache_blocks(air, vpu, fusion, air_only, gate, architecture, config, streaming)
        fusion_output = np.concatenate([block[2] for block in blocks])
        fusion_si = si_snr(clean, fusion_output)
        raw_si = si_snr(clean, air)
        for policy in policies:
            output = apply_policy(blocks, len(air), policy[0], policy[1])
            value = si_snr(clean, output)
            record = scores[policy]
            record["overall"].append(value)
            record[str(float(sample["snr_db"]))].append(value)
            record["fusion"].append(fusion_si)
            record[f"fusion_{float(sample['snr_db'])}"].append(fusion_si)
            record["raw"].append(raw_si)
            record["worse_raw"].append(float(value < raw_si))
            record["worse_fusion"].append(float(value < fusion_si))
        if index % 30 == 0:
            print(f"cached={index}/{len(test_samples)}", flush=True)

    summary = {}
    for policy, record in scores.items():
        summary[str(policy)] = {
            "temperature": policy[0],
            "fusion_floor": policy[1],
            "overall_si_snr": float(np.mean(record["overall"])),
            "si_snr_0db": float(np.mean(record["0.0"])),
            "si_snr_10db": float(np.mean(record["10.0"])),
            "si_snr_20db": float(np.mean(record["20.0"])),
            "fusion_si_snr": float(np.mean(record["fusion"])),
            "delta_overall": float(np.mean(np.asarray(record["overall"]) - np.asarray(record["fusion"]))),
            "delta_0db": float(np.mean(np.asarray(record["0.0"]) - np.asarray(record["fusion_0.0"]))),
            "delta_10db": float(np.mean(np.asarray(record["10.0"]) - np.asarray(record["fusion_10.0"]))),
            "delta_20db": float(np.mean(np.asarray(record["20.0"]) - np.asarray(record["fusion_20.0"]))),
            "worse_raw": int(sum(record["worse_raw"])),
            "worse_fusion": int(sum(record["worse_fusion"])),
        }
    ordered = sorted(summary.values(), key=lambda row: row["overall_si_snr"], reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "policy_search.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in ordered:
        print(
            f"T={row['temperature']:.2f} floor={row['fusion_floor']:.2f} "
            f"overall={row['overall_si_snr']:.6f} d0={row['delta_0db']:.6f} "
            f"d10={row['delta_10db']:.6f} d20={row['delta_20db']:.6f} "
            f"worse_raw={row['worse_raw']} worse_fusion={row['worse_fusion']}"
        )


if __name__ == "__main__":
    main()
