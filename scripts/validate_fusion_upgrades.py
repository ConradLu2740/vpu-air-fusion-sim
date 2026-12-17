import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.architectures import ComplexMaskNet, DeepFilterLiteNet, apply_spectral_model_streaming
from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.gating import GateNet, apply_gated_fusion_streaming, compute_gate_features
from vpu_fusion.model import FusionNet


def validate_checkpoints(air: np.ndarray, vpu: np.ndarray) -> None:
    gated_path = PROJECT_ROOT / "outputs_gated_fusion/gated_fusion_frozen.pt"
    if gated_path.exists():
        checkpoint = torch.load(gated_path, map_location="cpu", weights_only=False)
        config = SimConfig(**checkpoint["config"])
        streaming = StreamingConfig(**checkpoint["streaming"])
        fusion = FusionNet(in_channels=2, mask_max=config.mask_max).eval()
        air_only = FusionNet(in_channels=1, mask_max=config.mask_max).eval()
        gate = GateNet().eval()
        fusion.load_state_dict(checkpoint["fusion_state_dict"])
        air_only.load_state_dict(checkpoint["air_only_state_dict"])
        gate.load_state_dict(checkpoint["gate_state_dict"])
        output = apply_gated_fusion_streaming(
            air, vpu, fusion, air_only, gate, config, streaming, device=torch.device("cpu"),
        )
        assert output.shape == air.shape and np.isfinite(output).all()

    for combined_path in (
        PROJECT_ROOT / "outputs_gated_deep_filter/gated_fusion_frozen.pt",
        PROJECT_ROOT / "outputs_gated_deep_filter_auto/gated_fusion_frozen.pt",
    ):
        if not combined_path.exists():
            continue
        checkpoint = torch.load(combined_path, map_location="cpu", weights_only=False)
        config = SimConfig(**checkpoint["config"])
        streaming = StreamingConfig(**checkpoint["streaming"])
        architecture = checkpoint.get("fusion_architecture", "real_mask")
        if architecture == "deep_filter_lite":
            fusion = DeepFilterLiteNet(hidden_channels=16, taps=3).eval()
        elif architecture == "complex_mask":
            fusion = ComplexMaskNet().eval()
        else:
            fusion = FusionNet(in_channels=2, mask_max=config.mask_max).eval()
        air_only = FusionNet(in_channels=1, mask_max=config.mask_max).eval()
        gate = GateNet().eval()
        fusion.load_state_dict(checkpoint["fusion_state_dict"])
        air_only.load_state_dict(checkpoint["air_only_state_dict"])
        gate.load_state_dict(checkpoint["gate_state_dict"])
        output = apply_gated_fusion_streaming(
            air, vpu, fusion, air_only, gate, config, streaming, device=torch.device("cpu"),
            fusion_architecture=architecture,
            fusion_floor=float(checkpoint.get("fusion_floor", 0.0)),
            gate_temperature=float(checkpoint.get("gate_temperature", 1.0)),
        )
        assert output.shape == air.shape and np.isfinite(output).all()

    for architecture, path, model in (
        ("complex_mask", PROJECT_ROOT / "outputs_complex_mask_warm/model.pt", ComplexMaskNet().eval()),
        ("deep_filter_lite", PROJECT_ROOT / "outputs_deep_filter_lite_warm/model.pt", DeepFilterLiteNet(hidden_channels=16, taps=3).eval()),
    ):
        if not path.exists():
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = SimConfig(**checkpoint["config"])
        streaming = StreamingConfig(**checkpoint["streaming"])
        model.load_state_dict(checkpoint["state_dict"])
        output = apply_spectral_model_streaming(
            air, vpu, model, architecture, config, streaming, device=torch.device("cpu"),
        )
        assert output.shape == air.shape and np.isfinite(output).all()
    print("PASS saved gated, combined deep-filter, complex-mask, and deep-filter checkpoints")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", action="store_true")
    args = parser.parse_args()
    config = SimConfig(duration=0.3, frame_length=320, hop_length=160, n_fft=512)
    streaming = StreamingConfig(chunk_ms=20.0, history_ms=200.0, lookahead_ms=80.0)
    rng = np.random.default_rng(7)
    air = (0.05 * rng.standard_normal(4800)).astype(np.float64)
    vpu = (0.02 * rng.standard_normal(4800)).astype(np.float64)
    fusion = FusionNet(in_channels=2).eval()
    air_only = FusionNet(in_channels=1).eval()
    gate = GateNet().eval()
    features = compute_gate_features(air, vpu, air, air, 0, len(air))
    assert features.shape == (12,) and np.isfinite(features).all()
    with torch.no_grad():
        weights = gate(torch.from_numpy(features).unsqueeze(0))
    assert weights.shape == (1, 3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1), atol=1e-6)

    gated = apply_gated_fusion_streaming(
        air, vpu, fusion, air_only, gate, config, streaming, device=torch.device("cpu"),
    )
    assert gated.shape == air.shape and np.isfinite(gated).all()
    gated_auto = apply_gated_fusion_streaming(
        air, vpu, fusion, air_only, gate, config, streaming, device=torch.device("cpu"),
        fusion_floor=0.5, gate_temperature=0.15,
    )
    assert gated_auto.shape == air.shape and np.isfinite(gated_auto).all()

    complex_model = ComplexMaskNet().eval()
    deep_model = DeepFilterLiteNet(hidden_channels=16).eval()
    assert sum(parameter.numel() for parameter in complex_model.parameters()) < 20000
    assert sum(parameter.numel() for parameter in deep_model.parameters()) < 20000
    for architecture, model in (("complex_mask", complex_model), ("deep_filter_lite", deep_model)):
        output = apply_spectral_model_streaming(
            air, vpu, model, architecture, config, streaming, device=torch.device("cpu"),
        )
        assert output.shape == air.shape and np.isfinite(output).all()
    if args.checkpoints:
        validate_checkpoints(air, vpu)
    print("PASS gate features, gate weights, gated streaming, complex mask, deep filter Lite")


if __name__ == "__main__":
    main()
