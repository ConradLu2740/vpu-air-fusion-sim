import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.config import SimConfig
from vpu_fusion.model import FusionNet
from vpu_fusion.train import train_model


def main() -> None:
    config = SimConfig(duration=0.2, sample_rate=16000)
    rng = np.random.default_rng(4)
    samples = []
    for index in range(4):
        clean = (0.05 * rng.standard_normal(3200)).astype(np.float32)
        samples.append({
            "air": clean + (0.01 * rng.standard_normal(3200)).astype(np.float32),
            "vpu": (0.02 * rng.standard_normal(3200)).astype(np.float32),
            "clean": clean,
        })
    initial = FusionNet(in_channels=2)
    before = {key: value.clone() for key, value in initial.state_dict().items()}
    model = train_model(
        samples, config, epochs=1, batch_size=2, validation_samples=samples,
        initial_state=initial.state_dict(), device=torch.device("cpu"),
    )
    assert any(not torch.equal(before[key], model.state_dict()[key]) for key in before)
    assert np.isfinite(model.best_validation_si_snr)
    assert len(model.history) == 1 and np.isfinite(model.history[0]["train_loss"])
    assert "state" in model.optimizer_state_dict and "param_groups" in model.optimizer_state_dict
    with tempfile.TemporaryDirectory() as directory:
        latest = Path(directory) / "latest.pt"
        train_model(samples, config, epochs=1, batch_size=2, validation_samples=samples, device=torch.device("cpu"), checkpoint_path=latest)
        assert latest.exists()
        resumed = train_model(samples, config, epochs=2, batch_size=2, validation_samples=samples, device=torch.device("cpu"), resume_state=torch.load(latest, map_location="cpu", weights_only=False))
        assert [row["epoch"] for row in resumed.history] == [1, 2]
    print(f"PASS checkpoint initialization, resume, and training history: validation={model.best_validation_si_snr:.3f} dB")


if __name__ == "__main__":
    main()
