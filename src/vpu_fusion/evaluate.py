import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

import librosa
import numpy as np
import pesq
from pystoi import stoi

from .config import SimConfig


def si_snr(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    clean = clean - np.mean(clean)
    estimate = estimate - np.mean(estimate)
    projection = np.dot(estimate, clean) / (np.dot(clean, clean) + 1e-12)
    target = projection * clean
    noise = estimate - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def spectral_convergence(clean: np.ndarray, estimate: np.ndarray, config: SimConfig) -> float:
    clean_stft = np.abs(
        librosa.stft(
            np.asarray(clean, dtype=np.float32),
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.frame_length,
        )
    )
    estimate_stft = np.abs(
        librosa.stft(
            np.asarray(estimate, dtype=np.float32),
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.frame_length,
        )
    )
    return float(np.linalg.norm(clean_stft - estimate_stft) / (np.linalg.norm(clean_stft) + 1e-12))


def intelligibility_metrics(clean: np.ndarray, estimate: np.ndarray, sr: int) -> Dict[str, float]:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if clean.shape != estimate.shape or not np.isfinite(clean).all() or not np.isfinite(estimate).all():
        reason = "shape_mismatch" if clean.shape != estimate.shape else "non_finite_audio"
        return {"stoi": float("nan"), "pesq": float("nan"), "stoi_exclusion_reason": reason, "pesq_exclusion_reason": reason}
    try:
        stoi_value = float(stoi(clean, estimate, sr, extended=False))
        stoi_reason = None if np.isfinite(stoi_value) else "non_finite_metric"
    except Exception as error:
        stoi_value = float("nan")
        stoi_reason = f"{type(error).__name__}: {error}"
    try:
        mode = "wb" if sr == 16000 else "nb"
        pesq_value = float(pesq.pesq(sr, clean, estimate, mode))
        pesq_reason = None if np.isfinite(pesq_value) else "non_finite_metric"
    except Exception as error:
        pesq_value = float("nan")
        pesq_reason = f"{type(error).__name__}: {error}"
    return {"stoi": stoi_value, "pesq": pesq_value, "stoi_exclusion_reason": stoi_reason, "pesq_exclusion_reason": pesq_reason}


def evaluate_outputs(
    samples: Iterable[Dict[str, object]],
    outputs: Dict[str, Dict[str, np.ndarray]],
    config: SimConfig,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for sample in samples:
        name = str(sample["name"])
        clean = np.asarray(sample["clean"])
        row: Dict[str, object] = {
            "name": name,
            "noise_type": sample["noise_type"],
            "snr_db": sample["snr_db"],
            "speaker_id": sample.get("speaker_id"),
            "dataset": sample.get("dataset", "synthetic"),
            "reference_type": sample.get("reference_type", "air_clean"),
        }
        for method, estimate in outputs[name].items():
            row[f"{method}_si_snr"] = si_snr(clean, estimate)
            row[f"{method}_spectral"] = spectral_convergence(clean, estimate, config)
            metrics = intelligibility_metrics(clean, estimate, config.sample_rate)
            row[f"{method}_stoi"] = metrics["stoi"]
            row[f"{method}_pesq"] = metrics["pesq"]
            row[f"{method}_stoi_valid"] = bool(np.isfinite(metrics["stoi"]))
            row[f"{method}_pesq_valid"] = bool(np.isfinite(metrics["pesq"]))
            row[f"{method}_stoi_exclusion_reason"] = metrics["stoi_exclusion_reason"]
            row[f"{method}_pesq_exclusion_reason"] = metrics["pesq_exclusion_reason"]
        for method in outputs[name]:
            row[f"{method}_delta_si_snr"] = row[f"{method}_si_snr"] - row["raw_air_si_snr"]
            row[f"{method}_si_snr_valid"] = bool(np.isfinite(row[f"{method}_si_snr"]))
        rows.append(row)
    return rows


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def write_metrics(rows: List[Dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(rows), handle, ensure_ascii=False, indent=2, allow_nan=False)


def print_metrics(rows: List[Dict[str, object]]) -> None:
    methods = ["raw_air", "air_only", "rule", "neural", "neural_no_vpu"]
    print("name,method,si_snr_db,delta_si_snr_db,spectral_convergence,stoi,pesq")
    for row in rows:
        for method in methods:
            print(
                f"{row['name']},{method},{row[f'{method}_si_snr']:.3f},"
                f"{row[f'{method}_delta_si_snr']:.3f},{row[f'{method}_spectral']:.4f},"
                f"{row[f'{method}_stoi']:.4f},{row[f'{method}_pesq']:.4f}"
            )


def _valid_mean(values: Iterable[object]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float(np.mean(finite)) if finite.size else float("nan")


def print_summary(rows: List[Dict[str, object]]) -> None:
    methods = ["air_only", "rule", "neural", "neural_no_vpu"]
    print("summary_by_noise,method,mean_si_snr_db,mean_delta_si_snr_db,mean_stoi,mean_pesq")
    for noise_type in sorted({str(row["noise_type"]) for row in rows}):
        subset = [row for row in rows if row["noise_type"] == noise_type]
        for method in methods:
            mean_si = _valid_mean(row[f"{method}_si_snr"] for row in subset)
            mean_delta = _valid_mean(row[f"{method}_delta_si_snr"] for row in subset)
            mean_stoi = _valid_mean(row[f"{method}_stoi"] for row in subset)
            mean_pesq = _valid_mean(row[f"{method}_pesq"] for row in subset)
            print(f"{noise_type},{method},{mean_si:.3f},{mean_delta:.3f},{mean_stoi:.4f},{mean_pesq:.4f}")
