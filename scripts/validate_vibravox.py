import argparse
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig  # noqa: E402
from vpu_fusion.evaluate import evaluate_outputs  # noqa: E402
from vpu_fusion.vibravox import (  # noqa: E402
    VibravoxDataset,
    audit_speaker_splits,
    cache_is_valid,
    crop_audio_pair,
    decode_audio,
    estimate_mixture_gain,
    join_references,
    mix_sensor_noise,
    normalize_sensor,
    process_parquet,
    resample_audio,
)


def _wav_bytes(length: int = 4800, sr: int = 16000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.ones(length, dtype=np.float32) * 0.1, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def run_unit_checks() -> None:
    decoded, sr = decode_audio({"bytes": _wav_bytes(), "path": None})
    assert sr == 16000 and decoded.shape == (4800,)
    assert np.allclose(decoded, 0.1, atol=0.001)

    normalized = normalize_sensor(decoded, target_rms=0.08)
    assert np.isclose(np.sqrt(np.mean(normalized**2)), 0.08, rtol=1e-5)

    rng = np.random.default_rng(7)
    tone = np.sin(2 * np.pi * 440 * np.arange(4800) / 16000).astype(np.float32) * 0.1
    resampled = resample_audio(tone, 16000, 8000)
    assert len(resampled) == 2400 and np.isfinite(resampled).all()

    air = np.ones(4800, dtype=np.float32) * 0.1
    vpu = np.ones(4800, dtype=np.float32) * 0.01
    noise_air = np.ones(4800, dtype=np.float32) * 0.03
    noise_vpu = np.ones(4800, dtype=np.float32) * 0.003
    mixed = mix_sensor_noise(air, vpu, noise_air, noise_vpu, snr_db=20.0, bone_attenuation_db=6.0, seed=3)
    measured_air = 20 * np.log10(np.sqrt(np.mean(air**2)) / np.sqrt(np.mean((mixed["air"] - air) ** 2)))
    measured_vpu = 20 * np.log10(np.sqrt(np.mean(vpu**2)) / np.sqrt(np.mean((mixed["vpu"] - vpu) ** 2)))
    assert abs(measured_air - 20.0) < 1e-3
    assert abs(measured_vpu - 26.0) < 1e-3
    random_air_noise = np.arange(100, dtype=np.float32) + 1
    random_vpu_noise = random_air_noise * 10
    random_mixed = mix_sensor_noise(air[:48], vpu[:48], random_air_noise, random_vpu_noise, 20.0, 6.0, 9)
    expected_start = int(np.random.default_rng(9).integers(0, 53))
    expected_air = random_air_noise[expected_start : expected_start + 48]
    expected_air = expected_air * (np.sqrt(np.mean(air[:48] ** 2)) / np.sqrt(np.mean(expected_air**2)) * 10 ** (-20 / 20))
    assert np.allclose(random_mixed["air"] - air[:48], expected_air, atol=1e-6)
    expected_vpu = random_vpu_noise[expected_start : expected_start + 48]
    expected_vpu = expected_vpu * (np.sqrt(np.mean(vpu[:48] ** 2)) / np.sqrt(np.mean(expected_vpu**2)) * 10 ** (-26 / 20))
    assert np.allclose(random_mixed["vpu"] - vpu[:48], expected_vpu, atol=1e-6)

    noisy = [{"speaker_id": "s1", "sentence_id": 1, "air": mixed["air"]}]
    clean = [{"speaker_id": "s1", "sentence_id": 1, "air": air}]
    joined = join_references(noisy, clean)
    assert len(joined) == 1 and joined[0][0] is noisy[0] and joined[0][1] is clean[0]
    metadata_joined = join_references(
        [{"speaker_id": "s1", "sentence_id": 1}], [{"speaker_id": "s1", "sentence_id": 1}], require_audio=False,
    )
    assert len(metadata_joined) == 1
    subset_joined = join_references(
        [{"speaker_id": "s1", "sentence_id": 1}],
        [{"speaker_id": "s1", "sentence_id": 1}, {"speaker_id": "s1", "sentence_id": 2}],
        require_audio=False, allow_extra_clean=True,
    )
    assert len(subset_joined) == 1
    try:
        join_references(noisy, clean + clean)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate reference keys must fail")

    assert np.isclose(estimate_mixture_gain(air * 2.0, air), 2.0, rtol=1e-5)
    cropped, valid = crop_audio_pair(air[:100], vpu[:100], duration_samples=64, seed=2)
    assert cropped["air"].shape == (64,) and cropped["vpu"].shape == (64,) and valid == 64
    cropped, valid = crop_audio_pair(air[:40], vpu[:40], duration_samples=64, seed=2)
    assert cropped["air"].shape == (64,) and valid == 40 and np.all(cropped["air"][40:] == 0)
    audit_speaker_splits({"train": ["s1", "s2"], "validation": ["s3"], "test": ["s4"]})
    try:
        audit_speaker_splits({"train": ["s1"], "validation": ["s1"], "test": ["s2"]})
    except ValueError:
        pass
    else:
        raise AssertionError("speaker leakage must fail")
    import pyarrow as pa
    import pyarrow.parquet as pq

    audio_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    schema = pa.schema([
        ("audio.headset_microphone", audio_type),
        ("audio.temple_vibration_pickup", audio_type),
        ("speaker_id", pa.string()),
        ("duration", pa.float64()),
    ])
    table = pa.Table.from_pylist([
        {
            "audio.headset_microphone": {"bytes": _wav_bytes(1600), "path": None},
            "audio.temple_vibration_pickup": {"bytes": _wav_bytes(1600), "path": None},
            "speaker_id": "s1", "duration": 0.1,
        },
        {
            "audio.headset_microphone": {"bytes": _wav_bytes(3200), "path": None},
            "audio.temple_vibration_pickup": {"bytes": _wav_bytes(3200), "path": None},
            "speaker_id": "s2", "duration": 0.2,
        },
    ], schema=schema)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "source.parquet"
        target = Path(directory) / "cache"
        pq.write_table(table, source)
        records = process_parquet(source, target)
        assert len(records) == 2 and records[0]["length"] == 1600 and records[1]["length"] == 3200
        assert np.load(target / "air.npy", mmap_mode="r").shape == (4800,)
        assert np.load(target / "vpu.npy", mmap_mode="r").shape == (4800,)
        assert cache_is_valid(target, source)
        metadata_path = target / "meta.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["sample_rate"] = 8000
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        assert not cache_is_valid(target, source)
        metadata["sample_rate"] = 16000
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        index = {
            "clean_train": [{"shard": ".", "row": 0}, {"shard": ".", "row": 1}],
            "noise_train": [{"shard": ".", "row": 0}, {"shard": ".", "row": 1}],
            "sample_rate": 16000,
            "normalization": {"target_rms": 0.08, "air_source_rms": 0.1, "vpu_source_rms": 0.1},
        }
        with (target / "index.json").open("w", encoding="utf-8") as handle:
            json.dump(index, handle)
        dataset = VibravoxDataset(target, "train", duration_samples=64, seed=5)
        item = dataset[0]
        assert item["air"].shape == (64,) and item["vpu"].shape == (64,) and item["clean"].shape == (64,)
        assert np.isfinite(item["air"].numpy()).all() and item["speaker_id"] == "s1"
        dataset.close()
    metric_air = np.tile(air, 4)
    metric_sample = {
        "name": "s1_1", "clean": metric_air, "noise_type": "vibravox_official_mixed", "snr_db": 10.0,
        "speaker_id": "s1", "dataset": "vibravox", "reference_type": "paired_clean",
    }
    rows = evaluate_outputs([metric_sample], {"s1_1": {"raw_air": metric_air}}, SimConfig(duration=0.8))
    assert rows[0]["speaker_id"] == "s1" and rows[0]["dataset"] == "vibravox"
    assert rows[0]["reference_type"] == "paired_clean"
    assert rows[0]["raw_air_stoi_valid"] and rows[0]["raw_air_pesq_valid"]
    assert rows[0]["raw_air_stoi_exclusion_reason"] is None
    print("PASS unit checks: decode, normalize, resample, mixing, join, gain, leakage, parquet, dataset, metrics")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    run_unit_checks()
    if args.prepared_dir is not None:
        with (args.prepared_dir / "data_report.json").open(encoding="utf-8") as handle:
            report = json.load(handle)
        assert report["speaker_overlap"] == {}
        assert report["content_overlap"] == {}
        if report.get("download_limit_gib") is not None:
            assert report["download_gib"] <= report["download_limit_gib"]
        assert report["test_reference_count"] == report["test_noisy_count"]
        assert report["test_reference_count"] > 0
        dataset = VibravoxDataset(args.prepared_dir, "test", use_vpu=True)
        try:
            for position in sorted({0, len(dataset) - 1}):
                item = dataset[position]
                air = item["air"].numpy()
                clean = item["clean"].numpy()
                assert air.shape == clean.shape and np.isfinite(air).all() and np.isfinite(clean).all()
                gain = estimate_mixture_gain(air, clean)
                assert 0.5 <= gain <= 2.0
                if args.model is not None:
                    import torch
                    from vpu_fusion.model import FusionNet, apply_neural_fusion
                    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
                    model = FusionNet(in_channels=2)
                    model.load_state_dict(checkpoint["state_dict"])
                    output = apply_neural_fusion(air, item["vpu"].numpy(), model, SimConfig(duration=3.0), device=torch.device("cpu"))
                    assert output.shape == air.shape and np.isfinite(output).all()
        finally:
            dataset.close()
        print(f"PASS prepared data: {report['test_reference_count']} paired test samples, audio alignment and inference")


if __name__ == "__main__":
    main()
