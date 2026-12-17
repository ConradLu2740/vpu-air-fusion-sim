import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.evaluate import si_snr
from vpu_fusion.model import FusionNet, apply_neural_fusion
from vpu_fusion.rules import denoise_air_only
from vpu_fusion.streaming import StreamingFusionEngine
from vpu_fusion.train import FusionDataset


def test_quality():
    from vpu_fusion.quality import VpuQualityMonitor

    monitor = VpuQualityMonitor(block_size=160, silence_blocks=3, min_rms=1e-3)
    silent = np.zeros(160, dtype=np.float64)
    for _ in range(3):
        result = monitor.update(silent)
    assert result["usable"] is False and result["reason"] == "silence"

    speech = 0.1 * np.sin(2 * np.pi * 440 * np.arange(160) / 16000)
    result = monitor.update(speech)
    assert result["usable"] is True

    result = monitor.update(np.ones(160, dtype=np.float64))
    assert result["usable"] is False and result["reason"] == "clipped"

    config = SimConfig(duration=0.02, frame_length=256, hop_length=128, n_fft=256)
    model = FusionNet(in_channels=2)
    engine_monitor = VpuQualityMonitor(block_size=320, silence_blocks=3, min_rms=1e-3)
    engine = StreamingFusionEngine(
        model,
        config,
        StreamingConfig(chunk_ms=20.0, history_ms=0.0, lookahead_ms=0.0),
        device=torch.device("cpu"),
        vpu_monitor=engine_monitor,
        air_only_fallback=True,
    )
    speech_block = 0.1 * np.sin(2 * np.pi * 440 * np.arange(320) / 16000)
    for _ in range(3):
        engine.push(speech_block, np.zeros(320, dtype=np.float64))
    air = 0.05 * np.sin(2 * np.pi * 220 * np.arange(320) / 16000)
    output = engine.push(air, np.zeros(320, dtype=np.float64))
    expected = denoise_air_only(air, config)
    assert output is not None
    assert np.allclose(output, expected, atol=1e-6)
    assert engine.last_vpu_quality["usable"] is False


def test_confidence():
    from vpu_fusion.quality import VpuFusionConfidence

    monitor = VpuFusionConfidence(block_size=320, min_confidence=0.2, smoothing=0.5)
    t = np.arange(320) / 16000
    air = 0.1 * np.sin(2 * np.pi * 220 * t)
    vpu = 0.05 * np.sin(2 * np.pi * 220 * t)
    for _ in range(4):
        result = monitor.update(air, vpu)
    assert result["usable"] is True

    for _ in range(4):
        result = monitor.update(air, np.zeros(320))
    assert result["usable"] is False
    assert result["reason"] == "low_vpu_energy"


def test_sensor_noise():
    from vpu_fusion.synthesize import generate_dataset

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "speech.wav"
        t = np.arange(3200) / 16000
        speech = 0.1 * np.sin(2 * np.pi * 180 * t)
        sf.write(path, speech, 16000)
        config = SimConfig(
            duration=0.2,
            snr_levels=(10.0,),
            noise_types=("wind",),
            vpu_noise_attenuation_db=12.0,
        )
        samples = generate_dataset(
            config,
            input_wavs=[path],
            utterance_count=1,
            noise_realizations=1,
            randomize_physics=False,
        )
        sample = samples[0]
        assert "vpu_clean" in sample and "vpu_noise" in sample
        air_snr = 20 * np.log10(
            np.sqrt(np.mean(sample["clean"] ** 2)) / np.sqrt(np.mean(sample["noise"] ** 2))
        )
        vpu_snr = 20 * np.log10(
            np.sqrt(np.mean(sample["vpu_clean"] ** 2)) / np.sqrt(np.mean(sample["vpu_noise"] ** 2))
        )
        assert abs(air_snr - 10.0) < 0.1
        assert abs(vpu_snr - (air_snr + 12.0)) < 0.1
        correlation = np.corrcoef(sample["noise"], sample["vpu_noise"])[0, 1]
        assert correlation > 0.99


def test_splits():
    from vpu_fusion.splits import split_samples_by_voice

    samples = []
    for voice in range(5):
        for utterance in range(10):
            samples.append({
                "source_voice": f"voice-{voice}",
                "utterance_id": voice * 10 + utterance,
                "dry_clean": np.full(16, voice * 10 + utterance, dtype=np.float32),
            })
    train, validation, test = split_samples_by_voice(samples, seed=42)
    assert len(train) + len(validation) + len(test) == len(samples)
    train_voices = {sample["source_voice"] for sample in train}
    validation_voices = {sample["source_voice"] for sample in validation}
    test_voices = {sample["source_voice"] for sample in test}
    assert train_voices.isdisjoint(validation_voices)
    assert train_voices.isdisjoint(test_voices)
    assert validation_voices.isdisjoint(test_voices)

    custom = [
        {
            "source_voice": "custom",
            "utterance_id": index,
            "dry_clean": np.full(16, index, dtype=np.float32),
        }
        for index in range(10)
    ]
    train, validation, test = split_samples_by_voice(custom, seed=42)
    assert len(train) + len(validation) + len(test) == len(custom)
    train_ids = {sample["utterance_id"] for sample in train}
    validation_ids = {sample["utterance_id"] for sample in validation}
    test_ids = {sample["utterance_id"] for sample in test}
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_threshold():
    from vpu_fusion.aec import AdaptiveVpuThreshold, StreamingAEC

    values = [0.001] * 5 + [0.1] * 5 + [0.001] * 5
    prefix = AdaptiveVpuThreshold(block_ms=20.0, history_blocks=10, min_threshold=1e-4)
    full = AdaptiveVpuThreshold(block_ms=20.0, history_blocks=10, min_threshold=1e-4)
    prefix_decisions = [prefix.update(value)[0] for value in values[:10]]
    full_decisions = [full.update(value)[0] for value in values]
    assert prefix_decisions == full_decisions[:10]
    assert any(full_decisions[5:10])
    assert not any(full_decisions[10:])

    aec = StreamingAEC(
        16000,
        block_ms=20.0,
        vpu_threshold=AdaptiveVpuThreshold(block_ms=20.0, history_blocks=10),
    )
    block = np.zeros(320, dtype=np.float64)
    result = aec.push(block, block, 0.1 * np.sin(2 * np.pi * 440 * np.arange(320) / 16000))
    assert result["near_active"] is True


def test_gain():
    checkpoint = torch.load(
        PROJECT_ROOT / "outputs_low_latency/models/neural_fusion_100ms.pt",
        map_location="cpu",
        weights_only=False,
    )
    config = SimConfig(**checkpoint["config"])
    model = FusionNet(in_channels=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    inventory = [
        json.loads(line)
        for line in (PROJECT_ROOT / "outputs_final/inventory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    row = next(item for item in inventory if item["split"] == "test")
    name = row["name"]
    data_dir = PROJECT_ROOT / "outputs_final/data"
    air, _ = sf.read(data_dir / f"{name}_air.wav", dtype="float32")
    vpu, _ = sf.read(data_dir / f"{name}_vpu.wav", dtype="float32")
    clean, _ = sf.read(data_dir / f"{name}_clean.wav", dtype="float32")

    original = apply_neural_fusion(air, vpu, model, config, device=torch.device("cpu"), normalize_gain=True)
    half = apply_neural_fusion(air * 0.5, vpu * 0.5, model, config, device=torch.device("cpu"), normalize_gain=True)
    double = apply_neural_fusion(air * 2.0, vpu * 2.0, model, config, device=torch.device("cpu"), normalize_gain=True)
    assert abs(si_snr(clean, half) - si_snr(clean, original)) < 0.05
    assert abs(si_snr(clean, double) - si_snr(clean, original)) < 0.05
    assert np.linalg.norm(double - 2.0 * original) / np.linalg.norm(2.0 * original) < 1e-5

    dataset = FusionDataset(
        [{"air": air, "vpu": vpu, "clean": clean}],
        sample_rate=config.sample_rate,
        gain_augmentation_db=12.0,
        seed=42,
    )
    item = dataset[0]
    air_gain = float(np.dot(item["air"].numpy(), air) / np.dot(air, air))
    vpu_gain = float(np.dot(item["vpu"].numpy(), vpu) / np.dot(vpu, vpu))
    clean_gain = float(np.dot(item["clean"].numpy(), clean) / np.dot(clean, clean))
    assert np.isclose(air_gain, vpu_gain, rtol=1e-5)
    assert np.isclose(air_gain, clean_gain, rtol=1e-5)
    assert 10 ** (-12.0 / 20.0) <= air_gain <= 10 ** (12.0 / 20.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("quality", "confidence", "sensor-noise", "splits", "threshold", "gain", "all"), default="all")
    args = parser.parse_args()
    tests = {
        "quality": test_quality,
        "confidence": test_confidence,
        "sensor-noise": test_sensor_noise,
        "splits": test_splits,
        "threshold": test_threshold,
        "gain": test_gain,
    }
    selected = tests.values() if args.only == "all" else [tests[args.only]]
    for test in selected:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    main()
