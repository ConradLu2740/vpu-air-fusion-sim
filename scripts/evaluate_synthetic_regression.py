import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_vibravox import _load_model
from train_vibravox import _synthetic_splits
from vpu_fusion.config import SimConfig
from vpu_fusion.evaluate import evaluate_outputs, write_metrics
from vpu_fusion.model import apply_neural_fusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=PROJECT_ROOT / "outputs_final" / "models" / "neural_fusion.pt")
    parser.add_argument("--finetune", type=Path, default=PROJECT_ROOT / "outputs_real" / "models" / "selected_synthetic.pt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_real")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = SimConfig(duration=3.0)
    device = torch.device(args.device)
    baseline = _load_model(args.baseline, True, device, config)
    finetune = _load_model(args.finetune, True, device, config)
    _, _, test_samples = _synthetic_splits(config)
    outputs = {}
    for sample in test_samples:
        air = np.asarray(sample["air"])
        vpu = np.asarray(sample["vpu"])
        outputs[sample["name"]] = {
            "raw_air": air,
            "synthetic_baseline": apply_neural_fusion(air, vpu, baseline, config, device=device),
            "real_finetune": apply_neural_fusion(air, vpu, finetune, config, device=device),
        }
    rows = evaluate_outputs(test_samples, outputs, config)
    regression_dir = args.output_dir / "synthetic_regression_selected"
    write_metrics(rows, regression_dir)
    summary = {}
    for noise_type in sorted({sample["noise_type"] for sample in test_samples}):
        subset = [row for row in rows if row["noise_type"] == noise_type]
        baseline_mean = float(np.mean([row["synthetic_baseline_si_snr"] for row in subset]))
        finetune_mean = float(np.mean([row["real_finetune_si_snr"] for row in subset]))
        summary[noise_type] = {
            "samples": len(subset),
            "baseline_si_snr": baseline_mean,
            "finetune_si_snr": finetune_mean,
            "difference": finetune_mean - baseline_mean,
            "pass": finetune_mean - baseline_mean >= -0.10,
        }
    with (regression_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    if not all(item["pass"] for item in summary.values()):
        raise SystemExit("synthetic regression exceeded 0.10 dB")


if __name__ == "__main__":
    main()
