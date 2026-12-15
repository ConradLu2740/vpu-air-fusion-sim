import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig
from vpu_fusion.evaluate import evaluate_outputs, intelligibility_metrics, si_snr, write_metrics
from vpu_fusion.model import FusionNet, apply_neural_fusion, apply_neural_fusion_streaming
from vpu_fusion.rules import denoise_air_only, rule_fusion
from vpu_fusion.vibravox import VibravoxDataset, estimate_mixture_gain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, default=PROJECT_ROOT / "data_vibravox" / "prepared_capped")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_real")
    parser.add_argument("--synthetic-baseline", type=Path, default=PROJECT_ROOT / "outputs_final" / "models" / "neural_fusion.pt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--listening-count", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-streaming", action="store_true")
    return parser.parse_args()


def _load_model(path: Path, use_vpu: bool, device: torch.device, config: SimConfig):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", {})
    for key in ("sample_rate", "frame_length", "hop_length", "n_fft"):
        if key in saved_config and saved_config[key] != getattr(config, key):
            raise ValueError(f"checkpoint config mismatch for {path}: {key}")
    if "use_vpu" in checkpoint and bool(checkpoint["use_vpu"]) != use_vpu:
        raise ValueError(f"checkpoint use_vpu mismatch: {path}")
    model = FusionNet(in_channels=2 if use_vpu else 1).to(device)
    model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint)
    model.eval()
    return model


def _bootstrap_speaker_delta(rows, method: str, repeats: int = 2000) -> dict:
    by_speaker = {}
    for row in rows:
        if row["speaker_id"] is not None and np.isfinite(row[f"{method}_delta_si_snr"]):
            by_speaker.setdefault(row["speaker_id"], []).append(row[f"{method}_delta_si_snr"])
    means = np.asarray([np.mean(values) for values in by_speaker.values()], dtype=np.float64)
    if means.size == 0:
        return {"speakers": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(2026)
    samples = rng.choice(means, size=(repeats, len(means)), replace=True).mean(axis=1)
    return {
        "speakers": len(means),
        "mean": float(means.mean()),
        "speaker_std": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
        "ci95": [float(value) for value in np.percentile(samples, [2.5, 97.5])],
    }


def _summary(rows) -> dict:
    methods = sorted({key[: -len("_delta_si_snr")] for key in rows[0] if key.endswith("_delta_si_snr")})
    summary = {"samples": len(rows), "speakers": len({row["speaker_id"] for row in rows}), "methods": {}}
    for method in methods:
        values = np.asarray([row[f"{method}_si_snr"] for row in rows], dtype=np.float64)
        deltas = np.asarray([row[f"{method}_delta_si_snr"] for row in rows], dtype=np.float64)
        finite_deltas = deltas[np.isfinite(deltas)]
        stoi_values = np.asarray([row[f"{method}_stoi"] for row in rows], dtype=np.float64)
        pesq_values = np.asarray([row[f"{method}_pesq"] for row in rows], dtype=np.float64)
        stoi_reasons = {}
        pesq_reasons = {}
        for row in rows:
            stoi_reason = row[f"{method}_stoi_exclusion_reason"]
            pesq_reason = row[f"{method}_pesq_exclusion_reason"]
            if stoi_reason:
                stoi_reasons[stoi_reason] = stoi_reasons.get(stoi_reason, 0) + 1
            if pesq_reason:
                pesq_reasons[pesq_reason] = pesq_reasons.get(pesq_reason, 0) + 1
        summary["methods"][method] = {
            "mean_si_snr": float(np.nanmean(values)),
            "mean_delta_si_snr": float(np.nanmean(deltas)),
            "degraded_fraction": float(np.mean(finite_deltas < 0)) if finite_deltas.size else None,
            "speaker_bootstrap_delta": _bootstrap_speaker_delta(rows, method),
            "mean_stoi": float(np.nanmean(stoi_values)) if np.isfinite(stoi_values).any() else None,
            "mean_pesq": float(np.nanmean(pesq_values)) if np.isfinite(pesq_values).any() else None,
            "valid_si_snr": int(np.isfinite(values).sum()),
            "valid_stoi": int(np.isfinite(stoi_values).sum()),
            "valid_pesq": int(np.isfinite(pesq_values).sum()),
            "stoi_exclusion_reasons": stoi_reasons,
            "pesq_exclusion_reasons": pesq_reasons,
        }
    return summary


def _select_listening(rows, count: int, method: str):
    ordered = sorted(range(len(rows)), key=lambda index: rows[index][f"{method}_delta_si_snr"])
    quantiles = [group for group in np.array_split(np.asarray(ordered, dtype=int), 4) if len(group)]
    selected = []
    per_speaker = {}
    while len(selected) < count:
        added = False
        for group in quantiles:
            speakers = sorted({rows[index]["speaker_id"] for index in group})
            for speaker in speakers:
                candidates = [int(index) for index in group if rows[index]["speaker_id"] == speaker and int(index) not in selected]
                if not candidates or per_speaker.get(speaker, 0) >= 2:
                    continue
                selected.append(candidates[0])
                per_speaker[speaker] = per_speaker.get(speaker, 0) + 1
                added = True
                if len(selected) >= count:
                    break
            if len(selected) >= count:
                break
        if not added:
            break
    return selected


def _write_listening(output_dir: Path, selected, rows, outputs, config: SimConfig, preferred_method: str) -> None:
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    blocks = []
    for index in selected:
        row = rows[index]
        name = row["name"]
        for output_method, estimate in outputs[name].items():
            sf.write(audio_dir / f"{name}_{output_method}.wav", estimate, config.sample_rate, subtype="FLOAT")
        methods = "".join(
            f'<label><input type="radio" name="{html.escape(name)}" value="{html.escape(output_method)}" {"checked" if output_method == preferred_method else ""}> {html.escape(output_method)}</label>'
            for output_method in outputs[name]
        )
        players = "".join(
            f'<audio controls preload="none" class="{"active" if output_method == preferred_method else ""}" data-method="{html.escape(output_method)}"><source src="audio/{html.escape(name)}_{html.escape(output_method)}.wav" type="audio/wav"></audio>'
            for output_method in outputs[name]
        )
        blocks.append(
            f'<section><h2>{html.escape(name)}</h2><p>{html.escape(preferred_method)} ΔSI-SNR {row[f"{preferred_method}_delta_si_snr"]:.3f} dB</p>{methods}<div class="players">{players}</div></section>'
        )
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>Vibravox 独立测试试听</title>
<style>body{font:16px system-ui;max-width:1000px;margin:30px auto;padding:0 16px;background:#f6f5f2;color:#222}section{background:white;padding:16px;margin:16px 0;border-radius:10px}h2{font-size:18px}label{margin-right:14px}.players audio{display:none;width:100%;margin-top:10px}.players audio.active{display:block}</style>
<h1>Vibravox 独立测试试听</h1><p>每组先听 {PREFERRED}，再切换其他方法。所有音频来自未见说话人。</p>
<script>document.querySelectorAll('input[type=radio]').forEach(r=>r.addEventListener('change',()=>{const s=r.closest('section');s.querySelectorAll('audio').forEach(a=>a.classList.toggle('active',a.dataset.method===r.value));}));document.querySelectorAll('section').forEach(s=>s.querySelector('audio.active')?.classList.add('active'));</script>
""" + "\n".join(blocks) + "</html>"
    page = page.replace("{PREFERRED}", html.escape(preferred_method))
    (output_dir / "listening.html").write_text(page, encoding="utf-8")


def _estimates(item, models, config, device):
    air = item["air"].numpy()
    vpu = item["vpu"].numpy()
    rule_output, _ = rule_fusion(air, vpu, config)
    estimates = {"raw_air": air, "air_only": denoise_air_only(air, config), "rule": rule_output}
    for name, (model, use_vpu) in models.items():
        estimates[name] = apply_neural_fusion(air, vpu if use_vpu else None, model, config, device=device)
    return estimates


def main() -> None:
    args = parse_args()
    config = SimConfig(duration=3.0)
    device = torch.device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    models = {}
    paths = {
        "synthetic_zero_shot": (args.synthetic_baseline, True),
        "real_pretrain": (model_dir / "real_pretrain.pt", True),
        "real_pretrain_no_vpu": (model_dir / "real_pretrain_no_vpu.pt", False),
        "real_finetune_candidate": (model_dir / "real_pretrain_synthetic_finetune_candidate.pt", True),
    }
    for name, (path, use_vpu) in paths.items():
        if path.exists():
            models[name] = (_load_model(path, use_vpu, device, config), use_vpu)
    if "real_pretrain" not in models:
        raise FileNotFoundError(f"missing pretrained model: {model_dir / 'real_pretrain.pt'}")

    dataset = VibravoxDataset(args.prepared_dir, "test", use_vpu=True)
    if args.limit:
        dataset.records = dataset.records[: args.limit]
        dataset.references = dataset.references[: args.limit]
    qc = []
    rows = []
    partial_path = output_dir / "metrics_partial.jsonl"
    try:
        for index in range(len(dataset)):
            item = dataset[index]
            air = item["air"].numpy()
            clean = item["clean"].numpy()
            if not np.isfinite(air).all() or not np.isfinite(clean).all():
                raise ValueError(f"non-finite test audio: {item['name']}")
            gain = estimate_mixture_gain(air, clean)
            residual = air - gain * clean
            residual_ratio = float(np.sqrt(np.mean(residual**2)) / (np.sqrt(np.mean(air**2)) + 1e-12))
            qc.append({"name": item["name"], "speaker_id": item["speaker_id"], "mixture_gain": gain, "residual_ratio": residual_ratio})
        invalid_qc = [item for item in qc if not np.isfinite(item["mixture_gain"]) or not 0.5 <= item["mixture_gain"] <= 2.0 or item["residual_ratio"] < 1e-4]
        with (output_dir / "reference_qc.json").open("w", encoding="utf-8") as handle:
            json.dump(qc, handle, ensure_ascii=False, indent=2, allow_nan=False)
        if invalid_qc:
            raise ValueError(f"reference alignment failed for {len(invalid_qc)} samples: {invalid_qc[:3]}")
        print(f"reference_qc=PASS samples={len(qc)}", flush=True)
        with partial_path.open("w", encoding="utf-8") as partial:
            for index in range(len(dataset)):
                item = dataset[index]
                estimates = _estimates(item, models, config, device)
                sample = {
                    "name": item["name"], "clean": item["clean"].numpy(), "speaker_id": item["speaker_id"],
                    "noise_type": "vibravox_official_mixed", "snr_db": None,
                    "dataset": "vibravox", "reference_type": "paired_clean",
                }
                row = evaluate_outputs([sample], {sample["name"]: estimates}, config)[0]
                rows.append(row)
                partial.write(json.dumps(row, ensure_ascii=False) + "\n")
                if (index + 1) % 100 == 0:
                    partial.flush()
                    print(f"evaluated={index + 1}/{len(dataset)}", flush=True)
        write_metrics(rows, output_dir)
        summary = _summary(rows)
        with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        preferred_method = "real_pretrain"
        selected = _select_listening(rows, args.listening_count, preferred_method)
        listening_outputs = {}
        for index in selected:
            item = dataset[index]
            estimates = _estimates(item, models, config, device)
            estimates["clean"] = item["clean"].numpy()
            listening_outputs[item["name"]] = estimates
        _write_listening(output_dir, selected, rows, listening_outputs, config, preferred_method)
        partial_path.unlink(missing_ok=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

        if not args.skip_streaming and "real_pretrain" in models:
            model, _ = models["real_pretrain"]
            streaming_rows = []
            for index in selected:
                item = dataset[index]
                air = item["air"].numpy()
                vpu = item["vpu"].numpy()
                clean = item["clean"].numpy()
                offline = apply_neural_fusion(air, vpu, model, config, device=device)
                streamed = apply_neural_fusion_streaming(air, vpu, model, config, device=device)
                offline_metrics = intelligibility_metrics(clean, offline, config.sample_rate)
                streamed_metrics = intelligibility_metrics(clean, streamed, config.sample_rate)
                streaming_rows.append({
                    "name": item["name"],
                    "si_snr_difference": abs(si_snr(clean, offline) - si_snr(clean, streamed)),
                    "stoi_difference": abs(offline_metrics["stoi"] - streamed_metrics["stoi"]),
                    "pesq_difference": abs(offline_metrics["pesq"] - streamed_metrics["pesq"]),
                })
            with (output_dir / "streaming.json").open("w", encoding="utf-8") as handle:
                json.dump(streaming_rows, handle, indent=2)
            failures = [row for row in streaming_rows if row["si_snr_difference"] >= 0.5 or row["stoi_difference"] >= 0.01 or row["pesq_difference"] >= 0.1]
            if failures:
                raise ValueError(f"streaming regression failures: {failures[:3]}")
            print(f"streaming_max_si_difference={max(row['si_snr_difference'] for row in streaming_rows):.6f}", flush=True)
    finally:
        dataset.close()
    print(f"outputs={output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
