import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.architectures import DeepFilterLiteNet
from vpu_fusion.config import SimConfig
from vpu_fusion.gating import GateNet
from vpu_fusion.model import FusionNet


class DeepFilterExport(nn.Module):
    def __init__(self, model: DeepFilterLiteNet):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor):
        output = self.model(features)
        return output["gain"], output["coefficients"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export automatic fusion components to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs_gated_deep_filter_auto/gated_fusion_frozen.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("hf_pack_auto"))
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def export(model: nn.Module, dummy: torch.Tensor, path: Path, input_names: list[str], output_names: list[str], dynamic_axes: dict) -> None:
    torch.onnx.export(
        model, dummy, path, opset_version=17, input_names=input_names, output_names=output_names,
        dynamic_axes=dynamic_axes, dynamo=False,
    )
    onnx.checker.check_model(str(path))


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = SimConfig(**checkpoint["config"])
    fusion = DeepFilterLiteNet(in_channels=2, hidden_channels=16, taps=3, max_frequency_hz=4000.0).eval()
    air_only = FusionNet(in_channels=1, mask_max=config.mask_max).eval()
    gate = GateNet().eval()
    fusion.load_state_dict(checkpoint["fusion_state_dict"])
    air_only.load_state_dict(checkpoint["air_only_state_dict"])
    gate.load_state_dict(checkpoint["gate_state_dict"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fusion_wrapper = DeepFilterExport(fusion).eval()
    air_wrapper = air_only
    gate_wrapper = gate
    dummy_fusion = torch.randn(1, 2, 257, 31)
    dummy_air = torch.randn(1, 1, 257, 31)
    dummy_gate = torch.randn(1, 12)
    export(
        fusion_wrapper, dummy_fusion, args.output_dir / "deep_filter_lite.onnx",
        ["features"], ["gain", "coefficients"],
        {"features": {2: "freq", 3: "frames"}, "gain": {2: "freq", 3: "frames"}, "coefficients": {2: "freq", 3: "frames"}},
    )
    export(
        air_wrapper, dummy_air, args.output_dir / "air_only.onnx",
        ["features"], ["mask"],
        {"features": {2: "freq", 3: "frames"}, "mask": {2: "freq", 3: "frames"}},
    )
    export(
        gate_wrapper, dummy_gate, args.output_dir / "gate.onnx",
        ["features"], ["weights"], {},
    )

    rng = np.random.default_rng(42)
    report = {"opset": 17, "components": {}}
    for name, model, dummy, input_name, output_names in (
        ("deep_filter_lite", fusion_wrapper, dummy_fusion, "features", ["gain", "coefficients"]),
        ("air_only", air_wrapper, dummy_air, "features", ["mask"]),
        ("gate", gate_wrapper, dummy_gate, "features", ["weights"]),
    ):
        session = ort.InferenceSession(str(args.output_dir / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            reference = model(dummy)
        if not isinstance(reference, tuple):
            reference = (reference,)
        onnx_outputs = session.run(None, {input_name: dummy.numpy()})
        differences = []
        for expected, actual in zip(reference, onnx_outputs):
            expected_array = expected.numpy()
            differences.append(float(np.max(np.abs(expected_array - actual))))
        report["components"][name] = {"max_abs_difference": max(differences)}
        assert max(differences) < 1e-5
    (args.output_dir / "onnx_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
