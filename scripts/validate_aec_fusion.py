import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.aec import apply_aec
from vpu_fusion.config import SimConfig
from vpu_fusion.evaluate import intelligibility_metrics, si_snr
from vpu_fusion.model import FusionNet, apply_aec_neural_fusion, apply_neural_fusion
from vpu_fusion.physics import echo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate AEC followed by neural fusion.")
    parser.add_argument("--model", type=Path, default=Path("outputs_final/models/neural_fusion.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_aec/fusion"))
    parser.add_argument("--mu", type=float, default=0.2)
    return parser.parse_args()


def load_speech(path: Path, sample_rate: int) -> np.ndarray:
    audio, rate = sf.read(path, always_2d=False)
    array = np.asarray(audio, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if rate != sample_rate:
        array = resample_poly(array, sample_rate, rate)
    return array


def metrics(clean: np.ndarray, output: np.ndarray, sample_rate: int) -> dict:
    intelligibility = intelligibility_metrics(clean, output, sample_rate)
    return {
        "si_snr": si_snr(clean, output),
        "stoi": intelligibility["stoi"],
        "pesq": intelligibility["pesq"],
    }


def main() -> None:
    args = parse_args()
    sample_rate = 16000
    far = load_speech(PROJECT_ROOT / "assets/clean_speech_0.wav", sample_rate)
    near = np.zeros_like(far)
    speech = load_speech(PROJECT_ROOT / "assets/clean_speech_1.wav", sample_rate)
    start = int(2.0 * sample_rate)
    near[start:start + len(speech)] = 0.5 * speech[:len(near) - start]
    echo = echo_path(far, sample_rate, delay_ms=80.0, decay=0.35)
    air = near + echo

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint.get("config", {}))
    model = FusionNet(in_channels=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    device = torch.device("cpu")

    raw_cnn = apply_neural_fusion(air, near, model, config, device=device)
    aec_result = apply_aec(far, air, sample_rate, vpu=near, mu=args.mu)
    fused_result = apply_aec_neural_fusion(
        air, near, far, model, config, device=device, aec_options={"mu": args.mu},
    )
    region = slice(int(2.5 * sample_rate), int(5.0 * sample_rate))
    rows = {
        "raw_cnn": metrics(near[region], raw_cnn[region], sample_rate),
        "aec_only": metrics(near[region], aec_result["output"][region], sample_rate),
        "aec_cnn": metrics(near[region], fused_result["output"][region], sample_rate),
    }
    far_region = slice(sample_rate, int(2.0 * sample_rate))
    erle = 10 * np.log10(
        np.sum(echo[far_region] ** 2) / np.sum(aec_result["output"][far_region] ** 2)
    )
    assert erle >= 10.0, f"AEC ERLE too low: {erle:.3f} dB"
    assert rows["aec_cnn"]["si_snr"] >= rows["raw_cnn"]["si_snr"] + 1.0
    assert rows["aec_cnn"]["stoi"] >= rows["raw_cnn"]["stoi"]
    assert rows["aec_cnn"]["pesq"] >= rows["raw_cnn"]["pesq"]
    assert all(np.isfinite(value) for row in rows.values() for value in row.values())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(args.output_dir / "raw_cnn.wav", raw_cnn, sample_rate, subtype="FLOAT")
    sf.write(args.output_dir / "aec_only.wav", aec_result["output"], sample_rate, subtype="FLOAT")
    sf.write(args.output_dir / "aec_cnn.wav", fused_result["output"], sample_rate, subtype="FLOAT")
    report = {"aec_erle": erle, "metrics": rows, "delay_ms": aec_result["delay_ms"]}
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
