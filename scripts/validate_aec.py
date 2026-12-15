import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.aec import apply_aec, estimate_delay
from vpu_fusion.evaluate import si_snr
from vpu_fusion.physics import echo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate or run the AEC prototype.")
    parser.add_argument("--far", type=Path, help="Far-end reference WAV.")
    parser.add_argument("--near", type=Path, help="Near-end microphone WAV.")
    parser.add_argument("--vpu", type=Path, help="Optional VPU WAV for double-talk gating.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_aec"))
    parser.add_argument("--filter-ms", type=float, default=128.0)
    parser.add_argument("--block-ms", type=float, default=20.0)
    parser.add_argument("--mu", type=float, default=0.2)
    return parser.parse_args()


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, always_2d=False)
    array = np.asarray(audio, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if array.ndim != 1:
        raise ValueError(f"{path} must contain mono or stereo audio")
    return array, int(sample_rate)


def synthetic_checks(args: argparse.Namespace) -> None:
    sample_rate = 16000
    rng = np.random.default_rng(7)
    far = 0.1 * rng.standard_normal(sample_rate * 4)
    echo = echo_path(far, sample_rate, delay_ms=80.0, decay=0.35)
    delay = estimate_delay(far, echo, sample_rate)
    assert abs(delay - 1280) <= 1, f"delay mismatch: {delay}"

    result = apply_aec(
        far, echo, sample_rate,
        filter_ms=args.filter_ms, block_ms=args.block_ms, mu=args.mu,
    )
    region = slice(sample_rate, len(echo))
    erle = 10 * np.log10(np.sum(echo[region] ** 2) / np.sum(result["output"][region] ** 2))
    assert erle >= 10.0, f"ERLE too low: {erle:.3f} dB"

    far = 0.1 * rng.standard_normal(sample_rate * 6)
    echo = echo_path(far, sample_rate, delay_ms=80.0, decay=0.35)
    near_speech = np.zeros_like(far)
    near_speech[sample_rate * 2:sample_rate * 5] = 0.05 * rng.standard_normal(sample_rate * 3)
    result = apply_aec(
        far, echo + near_speech, sample_rate, vpu=near_speech,
        filter_ms=args.filter_ms, block_ms=args.block_ms, mu=args.mu,
    )
    far_region = slice(sample_rate, len(far))
    residual = result["output"][far_region] - near_speech[far_region]
    far_erle = 10 * np.log10(np.sum(echo[far_region] ** 2) / np.sum(residual ** 2))
    double_talk = slice(sample_rate * 2 + sample_rate // 2, sample_rate * 5)
    double_talk_si_snr = si_snr(near_speech[double_talk], result["output"][double_talk])
    assert far_erle >= 10.0, f"double-talk ERLE too low: {far_erle:.3f} dB"
    assert double_talk_si_snr >= 15.0, f"near-end distortion too high: {double_talk_si_snr:.3f} dB"
    assert result["double_talk_blocks"] > 0
    print(f"PASS delay={delay} samples ({delay * 1000 / sample_rate:.1f} ms)")
    print(f"PASS erle={erle:.3f} dB target>=10.000 dB")
    print(f"PASS double_talk_erle={far_erle:.3f} dB")
    print(f"PASS double_talk_near_end_si_snr={double_talk_si_snr:.3f} dB")
    print(f"PASS adaptation_blocks={result['adaptation_blocks']} double_talk_blocks={result['double_talk_blocks']}")


def run_files(args: argparse.Namespace) -> None:
    if bool(args.far) != bool(args.near):
        raise ValueError("--far and --near must be provided together")
    if args.vpu is not None and args.far is None:
        raise ValueError("--vpu requires --far and --near")
    far, sample_rate = read_mono(args.far)
    near, near_rate = read_mono(args.near)
    if sample_rate != near_rate:
        raise ValueError("far-end and near-end sample rates must match")
    vpu = None
    if args.vpu is not None:
        vpu, vpu_rate = read_mono(args.vpu)
        if vpu_rate != sample_rate:
            raise ValueError("VPU and near-end sample rates must match")

    result = apply_aec(
        far, near, sample_rate, vpu=vpu,
        filter_ms=args.filter_ms, block_ms=args.block_ms, mu=args.mu,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(args.output_dir / "far_end.wav", far, sample_rate, subtype="FLOAT")
    sf.write(args.output_dir / "near_end.wav", near, sample_rate, subtype="FLOAT")
    sf.write(args.output_dir / "aec_output.wav", result["output"], sample_rate, subtype="FLOAT")
    sf.write(args.output_dir / "echo_estimate.wav", result["echo_estimate"], sample_rate, subtype="FLOAT")
    input_rms = float(np.sqrt(np.mean(near ** 2)) + 1e-12)
    output_rms = float(np.sqrt(np.mean(result["output"] ** 2)) + 1e-12)
    metrics = {
        "sample_rate": sample_rate,
        "duration_seconds": len(near) / sample_rate,
        "delay_ms": result["delay_ms"],
        "input_rms": input_rms,
        "output_rms": output_rms,
        "level_change_db": 20 * np.log10(output_rms / input_rms),
        "adaptation_blocks": result["adaptation_blocks"],
        "double_talk_blocks": result["double_talk_blocks"],
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.far is None:
        synthetic_checks(args)
    else:
        run_files(args)


if __name__ == "__main__":
    main()
