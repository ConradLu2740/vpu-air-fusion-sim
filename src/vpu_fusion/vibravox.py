import hashlib
import io
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import signal


def decode_audio(value: object) -> Tuple[np.ndarray, int]:
    if isinstance(value, Mapping):
        if value.get("bytes") is not None:
            data, sample_rate = sf.read(io.BytesIO(value["bytes"]), dtype="float32", always_2d=False)
        elif value.get("path") is not None:
            data, sample_rate = sf.read(value["path"], dtype="float32", always_2d=False)
        elif value.get("array") is not None:
            data = np.asarray(value["array"], dtype=np.float32)
            sample_rate = int(value["sampling_rate"])
        else:
            raise ValueError("audio value has no bytes, path, or array")
    elif isinstance(value, (str, Path)):
        data, sample_rate = sf.read(value, dtype="float32", always_2d=False)
    else:
        data = np.asarray(value, dtype=np.float32)
        sample_rate = 48000
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    data = np.asarray(data, dtype=np.float32).reshape(-1)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("audio is empty or contains non-finite samples")
    return data, sample_rate


def process_parquet(
    source: Path,
    output_dir: Path,
    air_sensor: str = "audio.headset_microphone",
    vpu_sensor: str = "audio.temple_vibration_pickup",
    target_rate: int = 16000,
    revision: str = "unknown",
) -> List[Dict[str, object]]:
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    with pq.ParquetFile(source) as parquet:
        available = set(parquet.schema_arrow.names)
        columns = [air_sensor, vpu_sensor, "speaker_id", "duration"]
        if "sentence_id" in available:
            columns.append("sentence_id")
        air_parts = []
        vpu_parts = []
        records = []
        offset = 0
        for batch in parquet.iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                air, air_rate = decode_audio(row[air_sensor])
                vpu, vpu_rate = decode_audio(row[vpu_sensor])
                if air_rate != vpu_rate or len(air) != len(vpu):
                    raise ValueError(f"sensor rate/length mismatch in {source.name}")
                air = resample_audio(air, air_rate, target_rate)
                vpu = resample_audio(vpu, vpu_rate, target_rate)
                record = {
                    "speaker_id": str(row["speaker_id"]),
                    "sentence_id": int(row.get("sentence_id", -1)),
                    "source": source.name,
                    "offset": offset,
                    "length": len(air),
                    "native_duration": float(row["duration"]),
                    "duration": len(air) / target_rate,
                    "native_sample_rate": air_rate,
                    "air_rms": float(np.sqrt(np.mean(air.astype(np.float64) ** 2))),
                    "vpu_rms": float(np.sqrt(np.mean(vpu.astype(np.float64) ** 2))),
                    "air_sha256": hashlib.sha256(air.tobytes()).hexdigest(),
                    "vpu_sha256": hashlib.sha256(vpu.tobytes()).hexdigest(),
                }
                records.append(record)
                air_parts.append(air)
                vpu_parts.append(vpu)
                offset += len(air)
    if not records:
        raise ValueError(f"empty parquet: {source}")
    np.save(output_dir / "air.npy", np.concatenate(air_parts))
    np.save(output_dir / "vpu.npy", np.concatenate(vpu_parts))
    metadata = {
        "source": str(source),
        "source_sha256": _file_sha256(source),
        "revision": revision,
        "air_sensor": air_sensor,
        "vpu_sensor": vpu_sensor,
        "sample_rate": target_rate,
        "records": records,
    }
    _write_json_atomic(output_dir / "meta.json", metadata)
    return records


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def cache_is_valid(
    shard_dir: Path,
    source: Path,
    air_sensor: str = "audio.headset_microphone",
    vpu_sensor: str = "audio.temple_vibration_pickup",
    target_rate: int = 16000,
    revision: str = "unknown",
) -> bool:
    shard_dir = Path(shard_dir)
    try:
        with (shard_dir / "meta.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata["source_sha256"] != _file_sha256(source):
            return False
        if metadata["revision"] != revision or metadata["sample_rate"] != target_rate:
            return False
        if metadata["air_sensor"] != air_sensor or metadata["vpu_sensor"] != vpu_sensor:
            return False
        expected = sum(int(record["length"]) for record in metadata["records"])
        for name in ("air.npy", "vpu.npy"):
            array = np.load(shard_dir / name, mmap_mode="r")
            try:
                if array.ndim != 1 or len(array) != expected:
                    return False
            finally:
                array._mmap.close()
        return True
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return False


def resample_audio(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return np.asarray(data, dtype=np.float32).copy()
    divisor = np.gcd(source_rate, target_rate)
    return signal.resample_poly(data, target_rate // divisor, source_rate // divisor).astype(np.float32)


def normalize_sensor(data: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(np.asarray(data, dtype=np.float64)))))
    if rms < 1e-8:
        raise ValueError("cannot normalize a silent sensor signal")
    return (np.asarray(data, dtype=np.float32) * (target_rms / rms)).astype(np.float32)


def crop_audio_pair(
    air: np.ndarray,
    vpu: np.ndarray,
    duration_samples: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], int]:
    air = np.asarray(air, dtype=np.float32)
    vpu = np.asarray(vpu, dtype=np.float32)
    if air.shape != vpu.shape or air.size == 0 or duration_samples < 1:
        raise ValueError("air and VPU must have equal non-zero length and duration must be positive")
    valid = min(len(air), duration_samples)
    start = int(np.random.default_rng(seed).integers(0, len(air) - valid + 1))
    result = {}
    for name, data in (("air", air), ("vpu", vpu)):
        window = data[start : start + valid]
        if valid < duration_samples:
            window = np.pad(window, (0, duration_samples - valid))
        result[name] = np.asarray(window, dtype=np.float32)
    return result, valid


def _noise_window(noise: np.ndarray, length: int, start: int) -> np.ndarray:
    if len(noise) < length:
        repeats = int(np.ceil(length / len(noise)))
        noise = np.tile(noise, repeats)
    return noise[start : start + length]


def mix_sensor_noise(
    air: np.ndarray,
    vpu: np.ndarray,
    noise_air: np.ndarray,
    noise_vpu: np.ndarray,
    snr_db: float,
    bone_attenuation_db: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    air = np.asarray(air, dtype=np.float32)
    vpu = np.asarray(vpu, dtype=np.float32)
    if air.shape != vpu.shape or air.size == 0:
        raise ValueError("air and VPU must have the same non-zero length")
    noise_air = np.asarray(noise_air, dtype=np.float32)
    noise_vpu = np.asarray(noise_vpu, dtype=np.float32)
    if len(noise_air) != len(noise_vpu):
        raise ValueError("paired sensor noise must have the same length")
    if len(noise_air) < len(air):
        repeats = int(np.ceil(len(air) / len(noise_air)))
        noise_air = np.tile(noise_air, repeats)
        noise_vpu = np.tile(noise_vpu, repeats)
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, len(noise_air) - len(air) + 1))
    air_noise = _noise_window(noise_air, len(air), start)
    vpu_noise = _noise_window(noise_vpu, len(vpu), start)
    air_rms = float(np.sqrt(np.mean(air.astype(np.float64) ** 2)))
    vpu_rms = float(np.sqrt(np.mean(vpu.astype(np.float64) ** 2)))
    air_noise_rms = float(np.sqrt(np.mean(air_noise.astype(np.float64) ** 2)))
    vpu_noise_rms = float(np.sqrt(np.mean(vpu_noise.astype(np.float64) ** 2)))
    if min(air_rms, vpu_rms, air_noise_rms, vpu_noise_rms) < 1e-8:
        raise ValueError("speech and noise RMS must be positive")
    air_scale = air_rms / air_noise_rms * 10 ** (-snr_db / 20)
    vpu_scale = vpu_rms / vpu_noise_rms * 10 ** (-(snr_db + bone_attenuation_db) / 20)
    return {
        "air": air + air_noise * air_scale,
        "vpu": vpu + vpu_noise * vpu_scale,
    }


def _reference_key(record: Mapping[str, object]) -> Tuple[str, int]:
    return str(record["speaker_id"]), int(record["sentence_id"])


def join_references(
    noisy_records: Sequence[Dict[str, object]],
    clean_records: Sequence[Dict[str, object]],
    require_audio: bool = True,
    allow_extra_clean: bool = False,
) -> List[Tuple[Dict[str, object], Dict[str, object]]]:
    clean_map: Dict[Tuple[str, int], Dict[str, object]] = {}
    for record in clean_records:
        key = _reference_key(record)
        if key in clean_map:
            raise ValueError(f"duplicate clean reference key: {key}")
        clean_map[key] = record
    noisy_keys = set()
    joined = []
    for record in noisy_records:
        key = _reference_key(record)
        if key in noisy_keys:
            raise ValueError(f"duplicate noisy key: {key}")
        noisy_keys.add(key)
        if key not in clean_map:
            raise ValueError(f"missing clean reference: {key}")
        clean = clean_map[key]
        if require_audio and len(record["air"]) != len(clean["air"]):
            raise ValueError(f"reference length mismatch: {key}")
        if not require_audio and "length" in record and "length" in clean and record["length"] != clean["length"]:
            raise ValueError(f"reference length mismatch: {key}")
        joined.append((record, clean))
    if not allow_extra_clean and len(joined) != len(clean_map):
        raise ValueError("clean and noisy reference counts differ")
    return joined


def estimate_mixture_gain(noisy: np.ndarray, clean: np.ndarray) -> float:
    noisy = np.asarray(noisy, dtype=np.float64)
    clean = np.asarray(clean, dtype=np.float64)
    denominator = float(np.dot(clean, clean))
    if denominator < 1e-12:
        raise ValueError("clean reference has no energy")
    return float(np.dot(noisy, clean) / denominator)


class VibravoxDataset:
    def __init__(
        self,
        prepared_dir: Path,
        split: str,
        duration_samples: int = 48000,
        seed: int = 42,
        use_vpu: bool = True,
        bone_attenuation_db: float = 6.0,
    ):
        self.prepared_dir = Path(prepared_dir)
        with (self.prepared_dir / "index.json").open(encoding="utf-8") as handle:
            self.index = json.load(handle)
        self.split = split
        self.duration_samples = duration_samples
        self.seed = seed
        self.use_vpu = use_vpu
        self.bone_attenuation_db = bone_attenuation_db
        self.target_rms = float(self.index["normalization"]["target_rms"])
        self.air_scale = self.target_rms / float(self.index["normalization"]["air_source_rms"])
        self.vpu_scale = self.target_rms / float(self.index["normalization"]["vpu_source_rms"])
        self._shards = {}
        if split in ("train", "validation"):
            self.records = self._load_group(f"clean_{split}")
            noise_group = f"noise_{split}"
            self.noise_by_speaker = {}
            for record in self._load_group(noise_group):
                self.noise_by_speaker.setdefault(record["speaker_id"], []).append(record)
            missing = sorted({record["speaker_id"] for record in self.records} - set(self.noise_by_speaker))
            if missing:
                raise ValueError(f"missing noise records for {len(missing)} speakers: {missing[:5]}")
        elif split == "test":
            self.records = self._load_group("mixed_test")
            clean = self._load_group("clean_test")
            self.references = [reference for _, reference in join_references(self.records, clean, require_audio=False, allow_extra_clean=True)]
        else:
            raise ValueError(f"unknown split: {split}")

    def __len__(self) -> int:
        return len(self.records)

    def close(self) -> None:
        for shard in self._shards.values():
            for key in ("air", "vpu"):
                array = shard[key]
                if hasattr(array, "_mmap"):
                    array._mmap.close()
        self._shards.clear()

    def _load_group(self, group: str) -> List[Dict[str, object]]:
        records = []
        for entry in self.index[group]:
            shard = entry["shard"]
            if shard not in self._shards:
                shard_dir = self.prepared_dir / shard
                with (shard_dir / "meta.json").open(encoding="utf-8") as handle:
                    metadata = json.load(handle)
                self._shards[shard] = {
                    "air": np.load(shard_dir / "air.npy", mmap_mode="r"),
                    "vpu": np.load(shard_dir / "vpu.npy", mmap_mode="r"),
                    "metadata": metadata,
                }
            metadata = self._shards[shard]["metadata"]["records"][entry["row"]]
            record = dict(metadata)
            record["shard"] = shard
            record["row"] = entry["row"]
            records.append(record)
        return records

    def _audio(self, record: Dict[str, object]) -> Dict[str, np.ndarray]:
        shard = self._shards[record["shard"]]
        start = int(record["offset"])
        end = start + int(record["length"])
        return {
            "air": np.asarray(shard["air"][start:end], dtype=np.float32) * self.air_scale,
            "vpu": np.asarray(shard["vpu"][start:end], dtype=np.float32) * self.vpu_scale,
        }

    def __getitem__(self, position: int) -> Dict[str, object]:
        import torch

        record = self.records[position]
        clean = self._audio(record if self.split != "test" else self.references[position])
        if self.split == "test":
            noisy = self._audio(record)
            return self._item(noisy["air"], noisy["vpu"] if self.use_vpu else None, clean["air"], record)
        pair, valid_length = crop_audio_pair(clean["air"], clean["vpu"], self.duration_samples, self.seed + position)
        noise_record = self.noise_by_speaker[record["speaker_id"]][position % len(self.noise_by_speaker[record["speaker_id"]])]
        noise = self._audio(noise_record)
        snr_db = (0.0, 10.0, 20.0)[position % 3]
        mixed = mix_sensor_noise(
            pair["air"], pair["vpu"], noise["air"], noise["vpu"],
            snr_db=snr_db, bone_attenuation_db=self.bone_attenuation_db, seed=self.seed + position,
        )
        item = self._item(mixed["air"], mixed["vpu"] if self.use_vpu else None, pair["air"], record, snr_db)
        item["valid_length"] = valid_length
        return item

    def _item(self, air, vpu, clean, record, snr_db=None, valid_length=None):
        import torch

        item = {
            "air": torch.from_numpy(np.asarray(air, dtype=np.float32)),
            "clean": torch.from_numpy(np.asarray(clean, dtype=np.float32)),
            "speaker_id": str(record["speaker_id"]),
            "sentence_id": int(record["sentence_id"]),
            "name": f"{record['speaker_id']}_{record['sentence_id']}",
        }
        if vpu is not None:
            item["vpu"] = torch.from_numpy(np.asarray(vpu, dtype=np.float32))
        if snr_db is not None:
            item["snr_db"] = snr_db
        if valid_length is not None:
            item["valid_length"] = valid_length
        return item


def audit_speaker_splits(splits: Mapping[str, Sequence[str]]) -> Dict[str, List[str]]:
    speakers = {name: set(values) for name, values in splits.items()}
    overlap: Dict[str, List[str]] = {}
    names = list(speakers)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            common = sorted(speakers[left] & speakers[right])
            if common:
                overlap[f"{left}:{right}"] = common
    if overlap:
        raise ValueError(f"speaker leakage: {overlap}")
    return overlap
