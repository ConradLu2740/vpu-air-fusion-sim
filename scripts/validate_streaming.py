import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig
from vpu_fusion.evaluate import intelligibility_metrics, si_snr
from vpu_fusion.model import FusionNet, apply_neural_fusion, apply_neural_fusion_streaming
from vpu_fusion.physics import (
    air_path,
    apply_bluetooth_channel,
    bone_path,
    echo_path,
    sample_physics_params,
)
from vpu_fusion.synthesize import ensure_clean_speechs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("outputs_final/models/neural_fusion.pt"))
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--chunk-ms", type=float, default=20.0)
    parser.add_argument("--lookahead-ms", type=float, default=500.0)
    args = parser.parse_args()

    config = SimConfig(duration=args.duration)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speech = ensure_clean_speechs(config, cache_dir=PROJECT_ROOT / "assets", count=2)
    rng = np.random.default_rng(123)
    params = sample_physics_params(rng)
    near_clean = air_path(speech[0], config.sample_rate, params, rng)
    vpu = bone_path(speech[0], config.sample_rate, params, rng)
    far_echo = echo_path(speech[1], config.sample_rate, delay_ms=80.0, decay=0.35)
    air = near_clean + 0.5 * far_echo
    frame = int(0.02 * config.sample_rate)
    packet_count = (len(air) + frame - 1) // frame
    packet_mask = rng.random(packet_count) >= 0.01
    air = apply_bluetooth_channel(
        air,
        config.sample_rate,
        delay_ms=20.0,
        packet_loss=0.01,
        rng=rng,
        packet_mask=packet_mask,
    )
    vpu = apply_bluetooth_channel(
        vpu,
        config.sample_rate,
        delay_ms=20.0,
        packet_loss=0.01,
        rng=rng,
        packet_mask=packet_mask,
    )

    checkpoint = torch.load(args.model, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model = FusionNet(in_channels=2).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    offline = apply_neural_fusion(air, vpu, model, config, device=device)
    streaming = apply_neural_fusion_streaming(
        air,
        vpu,
        model,
        config,
        device=device,
        chunk_ms=args.chunk_ms,
        lookahead_ms=args.lookahead_ms,
    )
    assert len(offline) == len(near_clean) and len(streaming) == len(near_clean)
    assert np.isfinite(offline).all() and np.isfinite(streaming).all()

    offline_metrics = intelligibility_metrics(near_clean, offline, config.sample_rate)
    streaming_metrics = intelligibility_metrics(near_clean, streaming, config.sample_rate)
    offline_si = si_snr(near_clean, offline)
    streaming_si = si_snr(near_clean, streaming)
    latency_ms = args.lookahead_ms + args.chunk_ms
    si_diff = abs(offline_si - streaming_si)
    stoi_diff = abs(offline_metrics["stoi"] - streaming_metrics["stoi"])
    pesq_diff = abs(offline_metrics["pesq"] - streaming_metrics["pesq"])
    waveform_rmse = float(np.sqrt(np.mean((offline - streaming) ** 2)))
    assert si_diff < 0.5, f"streaming SI-SNR drift too large: {si_diff}"
    assert stoi_diff < 0.01, f"streaming STOI drift too large: {stoi_diff}"
    assert pesq_diff < 0.1, f"streaming PESQ drift too large: {pesq_diff}"
    assert np.isfinite([offline_si, streaming_si, offline_metrics["stoi"], streaming_metrics["stoi"]]).all()
    print(f"PASS lengths={len(offline)}/{len(streaming)} finite=True")
    print(f"offline_si_snr={offline_si:.3f}dB stoi={offline_metrics['stoi']:.4f} pesq={offline_metrics['pesq']:.4f}")
    print(f"streaming_si_snr={streaming_si:.3f}dB stoi={streaming_metrics['stoi']:.4f} pesq={streaming_metrics['pesq']:.4f}")
    print(f"streaming_latency_ms={latency_ms:.1f}")
    print(f"offline_streaming_si_diff={si_diff:.3f}dB waveform_rmse={waveform_rmse:.6f}")


if __name__ == "__main__":
    main()
