import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from train_vibravox import _synthetic_splits
from vpu_fusion.config import SimConfig
from vpu_fusion.model import FusionNet
from vpu_fusion.train import FusionDataset, _validation_si_snr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=PROJECT_ROOT / "outputs_final" / "models" / "neural_fusion.pt")
    parser.add_argument("--candidate", type=Path, default=PROJECT_ROOT / "outputs_real" / "models" / "real_pretrain_synthetic_finetune.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs_real" / "models" / "real_pretrain_synthetic_finetune.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    config = SimConfig(duration=3.0)
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=False)
    candidate = torch.load(args.candidate, map_location="cpu", weights_only=False)
    baseline_state = baseline["state_dict"]
    candidate_state = candidate["state_dict"]
    _, validation, _ = _synthetic_splits(config)
    loader = DataLoader(FusionDataset(validation, use_vpu=True), batch_size=8, shuffle=False)
    scores = {}
    states = {}
    for alpha in torch.linspace(0, 1, 9).tolist():
        state = {key: (1 - alpha) * baseline_state[key] + alpha * candidate_state[key] for key in baseline_state}
        model = FusionNet(in_channels=2).to(device)
        model.load_state_dict(state)
        score = _validation_si_snr(model, loader, config, True, device)
        scores[f"{alpha:.3f}"] = score
        states[f"{alpha:.3f}"] = state
        print(f"alpha={alpha:.3f} validation_si_snr={score:.6f}", flush=True)
    best_alpha = max(scores, key=scores.get)
    raw_path = args.output.with_name(args.output.stem + "_before_soup.pt")
    if args.candidate == args.output and not raw_path.exists():
        shutil.copy2(args.output, raw_path)
    torch.save({
        "state_dict": states[best_alpha], "config": asdict(config), "use_vpu": True,
        "stage": "synthetic_finetune_model_soup", "soup_alpha": float(best_alpha),
        "soup_validation_si_snr": scores[best_alpha], "soup_scores": scores,
        "baseline": str(args.baseline), "candidate": str(raw_path if args.candidate == args.output else args.candidate),
    }, args.output)
    with (args.output.parent / "model_soup_selection.json").open("w", encoding="utf-8") as handle:
        json.dump({"selected_alpha": float(best_alpha), "validation_si_snr": scores}, handle, indent=2)
    print(f"selected_alpha={best_alpha} validation={scores[best_alpha]:.6f} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
