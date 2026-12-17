import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import SimConfig, StreamingConfig
from .model import FusionNet, _features, _istft_torch, _stft_torch


class FusionDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, object]],
        use_vpu: bool = True,
        sample_rate: int = 16000,
        streaming: Optional[StreamingConfig] = None,
        seed: int = 0,
        random_chunks: bool = True,
        gain_augmentation_db: float = 0.0,
        vpu_dropout_prob: float = 0.0,
        high_snr_threshold_db: float = 15.0,
        high_snr_loss_weight: float = 1.0,
    ):
        self.samples = samples
        self.use_vpu = use_vpu
        self.sample_rate = sample_rate
        self.streaming = streaming
        self.rng = np.random.default_rng(seed)
        self.random_chunks = random_chunks
        self.gain_augmentation_db = gain_augmentation_db
        self.vpu_dropout_prob = vpu_dropout_prob
        self.high_snr_threshold_db = high_snr_threshold_db
        self.high_snr_loss_weight = high_snr_loss_weight
        if gain_augmentation_db < 0:
            raise ValueError("gain_augmentation_db must be non-negative")
        if not 0.0 <= vpu_dropout_prob <= 1.0:
            raise ValueError("vpu_dropout_prob must be between 0 and 1")

    def __len__(self) -> int:
        return len(self.samples)

    def _bounds(self, array_length: int) -> tuple[int, int, int, int]:
        if self.streaming is None:
            return 0, array_length, 0, array_length
        chunk = max(1, int(self.sample_rate * self.streaming.chunk_ms / 1000))
        history = max(0, int(self.sample_rate * self.streaming.history_ms / 1000))
        lookahead = max(0, int(self.sample_rate * self.streaming.lookahead_ms / 1000))
        minimum = history + chunk + lookahead
        length = max(array_length, minimum)
        target_length = max(chunk, length - history - lookahead)
        return 0, length, history, target_length

    @staticmethod
    def _slice(array: np.ndarray, start: int, length: int) -> np.ndarray:
        segment = array[start:start + length]
        if len(segment) < length:
            segment = np.pad(segment, (0, length - len(segment)), mode="reflect")
        return segment

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        air = np.asarray(sample["air"], dtype=np.float32)
        clean = np.asarray(sample["clean"], dtype=np.float32)
        start, length, target_start, target_length = self._bounds(len(air))
        item = {
            "air": torch.from_numpy(self._slice(air, start, length)),
            "clean": torch.from_numpy(self._slice(clean, start, length)),
            "target_start": torch.tensor(target_start, dtype=torch.long),
            "target_length": torch.tensor(target_length, dtype=torch.long),
        }
        dropout = False
        if self.use_vpu:
            vpu = np.asarray(sample["vpu"], dtype=np.float32)
            vpu = self._slice(vpu, start, length)
            if self.rng.random() < self.vpu_dropout_prob:
                dropout = True
                if self.rng.random() < 0.7:
                    vpu = np.zeros_like(vpu)
                else:
                    vpu = vpu + self.rng.standard_normal(vpu.shape).astype(np.float32) * float(np.std(vpu))
            item["vpu"] = torch.from_numpy(vpu)
            item["vpu_dropout"] = torch.tensor(float(dropout))
        snr_db = float(sample.get("snr_db", 0.0))
        item["loss_weight"] = torch.tensor(
            self.high_snr_loss_weight if snr_db >= self.high_snr_threshold_db else 1.0,
            dtype=torch.float32,
        )
        if self.gain_augmentation_db > 0:
            gain_db = float(self.rng.uniform(-self.gain_augmentation_db, self.gain_augmentation_db))
            gain = 10 ** (gain_db / 20.0)
            for key in ("air", "clean", "vpu"):
                if key in item:
                    item[key] = item[key] * gain
        return item


def si_snr_per_sample(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (estimate * target).sum(dim=-1, keepdim=True) / (target.square().sum(dim=-1, keepdim=True) + 1e-8)
    target_component = projection * target
    noise = estimate - target_component
    ratio = 10 * torch.log10((target_component.square().sum(dim=-1) + 1e-8) / (noise.square().sum(dim=-1) + 1e-8))
    return ratio.squeeze(-1)


def si_snr(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return si_snr_per_sample(estimate, target).mean()


def _target_slices(batch: Dict[str, torch.Tensor], config: SimConfig) -> tuple[slice, slice]:
    if "target_start" not in batch:
        return slice(None), slice(None)
    start = int(batch["target_start"][0].item())
    length = int(batch["target_length"][0].item())
    if start == 0 and length == batch["air"].shape[-1]:
        return slice(None), slice(None)
    frame_start = start // config.hop_length
    frame_end = (start + length + config.hop_length - 1) // config.hop_length
    return slice(start, start + length), slice(frame_start, frame_end)


def _loss_for_batch(
    batch: Dict[str, torch.Tensor],
    model: FusionNet,
    config: SimConfig,
    use_vpu: bool,
    air_only_teacher: Optional[FusionNet] = None,
) -> torch.Tensor:
    air = batch["air"]
    clean = batch["clean"]
    vpu = batch["vpu"] if use_vpu else None
    air_spectrum = _stft_torch(air, config)
    clean_spectrum = _stft_torch(clean, config)
    vpu_spectrum = _stft_torch(vpu, config) if vpu is not None else None
    mask = model(_features(air_spectrum, vpu_spectrum))
    estimated_spectrum = (air_spectrum.unsqueeze(1) * mask).squeeze(1)
    estimated = _istft_torch(estimated_spectrum, config, clean.shape[-1])
    wave_slice, spectrum_slice = _target_slices(batch, config)
    estimated_si_snr = si_snr_per_sample(estimated[..., wave_slice], clean[..., wave_slice])
    raw_si_snr = si_snr_per_sample(air[..., wave_slice], clean[..., wave_slice])
    spectral = torch.mean(
        torch.abs(estimated_spectrum[..., spectrum_slice] - clean_spectrum[..., spectrum_slice]) ** 2,
        dim=(-2, -1),
    )
    regression = torch.relu(raw_si_snr - estimated_si_snr)
    weights = batch.get("loss_weight", torch.ones_like(estimated_si_snr))
    loss = weights * (
        -estimated_si_snr
        + config.spectral_loss_weight * spectral
        + config.regression_loss_weight * regression
    )
    if air_only_teacher is not None and use_vpu and "vpu_dropout" in batch:
        dropout = batch["vpu_dropout"] > 0.5
        if torch.any(dropout):
            with torch.no_grad():
                teacher_mask = air_only_teacher(_features(air_spectrum, None))
                teacher_spectrum = (air_spectrum.unsqueeze(1) * teacher_mask).squeeze(1)
                teacher_estimated = _istft_torch(teacher_spectrum, config, clean.shape[-1])
            consistency = torch.mean(
                (estimated[dropout][..., wave_slice] - teacher_estimated[dropout][..., wave_slice]) ** 2,
                dim=-1,
            )
            loss = loss + config.air_only_consistency_weight * consistency.mean() * dropout.float().mean()
    return loss.mean()


@torch.no_grad()
def _validation_si_snr(
    model: FusionNet,
    loader: DataLoader,
    config: SimConfig,
    use_vpu: bool,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        air = batch["air"]
        clean = batch["clean"]
        vpu = batch["vpu"] if use_vpu else None
        air_spectrum = _stft_torch(air, config)
        vpu_spectrum = _stft_torch(vpu, config) if vpu is not None else None
        mask = model(_features(air_spectrum, vpu_spectrum))
        estimated_spectrum = (air_spectrum.unsqueeze(1) * mask).squeeze(1)
        estimated = _istft_torch(estimated_spectrum, config, clean.shape[-1])
        wave_slice, _ = _target_slices(batch, config)
        total += float(si_snr(estimated[..., wave_slice], clean[..., wave_slice])) * clean.shape[0]
        count += clean.shape[0]
    return total / max(count, 1)


def train_model(
    samples: Sequence[Dict[str, object]],
    config: SimConfig,
    use_vpu: bool = True,
    epochs: int = 60,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
    validation_samples: Optional[Sequence[Dict[str, object]]] = None,
    patience: int = 10,
    initial_state: Optional[Dict[str, torch.Tensor]] = None,
    checkpoint_path: Optional[Path] = None,
    resume_state: Optional[Dict[str, object]] = None,
    streaming: Optional[StreamingConfig] = None,
    air_only_teacher: Optional[FusionNet] = None,
) -> FusionNet:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FusionDataset(
        samples, use_vpu=use_vpu, sample_rate=config.sample_rate,
        streaming=streaming, seed=seed, random_chunks=True,
        gain_augmentation_db=config.gain_augmentation_db,
        vpu_dropout_prob=config.vpu_dropout_prob if use_vpu else 0.0,
        high_snr_threshold_db=config.high_snr_threshold_db,
        high_snr_loss_weight=config.high_snr_loss_weight,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    model = FusionNet(in_channels=2 if use_vpu else 1, mask_max=config.mask_max).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    validation_loader = None
    if validation_samples:
        validation_loader = DataLoader(
            FusionDataset(
                validation_samples, use_vpu=use_vpu, sample_rate=config.sample_rate,
                streaming=streaming, seed=seed + 1, random_chunks=False,
                gain_augmentation_db=0.0,
                vpu_dropout_prob=0.0,
                high_snr_threshold_db=config.high_snr_threshold_db,
                high_snr_loss_weight=1.0,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
    best_score = float("-inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    start_epoch = 0
    if resume_state is not None:
        model.load_state_dict(resume_state["model_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        random.setstate(resume_state["python_rng"])
        np.random.set_state(resume_state["numpy_rng"])
        torch.set_rng_state(torch.as_tensor(resume_state["torch_rng"], dtype=torch.uint8, device="cpu"))
        if torch.cuda.is_available() and resume_state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([torch.as_tensor(state, dtype=torch.uint8, device="cpu") for state in resume_state["cuda_rng"]])
        start_epoch = int(resume_state["epoch"])
        best_score = float(resume_state["best_score"])
        best_state = resume_state["best_state"]
        best_epoch = int(resume_state["best_epoch"])
        stale_epochs = int(resume_state["stale_epochs"])
        history = list(resume_state["history"])
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = _loss_for_batch(batch, model, config, use_vpu, air_only_teacher=air_only_teacher)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1
        epoch_record = {"epoch": epoch + 1, "train_loss": total_loss / max(batch_count, 1), "validation_si_snr": None}
        if validation_loader is not None:
            score = _validation_si_snr(model, validation_loader, config, use_vpu, device)
            epoch_record["validation_si_snr"] = score
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_epoch = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1
        history.append(epoch_record)
        print(f"epoch={epoch + 1} loss={epoch_record['train_loss']:.4f} validation_si_snr={epoch_record['validation_si_snr']}", flush=True)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_score": best_score,
                "best_state": best_state,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "history": history,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "streaming": asdict(streaming) if streaming is not None else None,
            }, temporary)
            temporary.replace(checkpoint_path)
        if validation_loader is not None and stale_epochs >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_validation_si_snr = best_score
    model.best_epoch = best_epoch
    model.history = history
    model.optimizer_state_dict = optimizer.state_dict()
    model.eval()
    return model
