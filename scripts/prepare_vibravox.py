import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download, list_repo_files

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.vibravox import _write_json_atomic, audit_speaker_splits, cache_is_valid, join_references, process_parquet

MAIN_REPO = "Cnam-LMSSC/vibravox"
MIXED_REPO = "Cnam-LMSSC/vibravox_mixed_for_spkv"
MAIN_REVISION = "cc59d58fa5859c5b8d82cf2f2d6bde0490550b8e"
MIXED_REVISION = "884441b4aaf07afbc04a5d6f8cd2c85e47549696"
AIR_SENSOR = "audio.headset_microphone"
VPU_SENSOR = "audio.temple_vibration_pickup"

PILOT_FILES = {
    "clean_train": [(MAIN_REPO, MAIN_REVISION, "speech_clean/train-00000-of-00201.parquet")],
    "clean_validation": [(MAIN_REPO, MAIN_REVISION, "speech_clean/validation-00000-of-00024.parquet")],
    "clean_test": [(MAIN_REPO, MAIN_REVISION, "speech_clean/test-00000-of-00030.parquet")],
    "noise_train": [(MAIN_REPO, MAIN_REVISION, "speechless_noisy/train-00000-of-00050.parquet")],
    "noise_validation": [(MAIN_REPO, MAIN_REVISION, "speechless_noisy/validation-00000-of-00006.parquet")],
    "mixed_test": [(MIXED_REPO, MIXED_REVISION, "speech_noisy_mixed/test-00000-of-00016.parquet")],
}
FULL_PATTERNS = {
    "clean_train": (MAIN_REPO, MAIN_REVISION, "speech_clean/train-*.parquet"),
    "clean_validation": (MAIN_REPO, MAIN_REVISION, "speech_clean/validation-*.parquet"),
    "clean_test": (MAIN_REPO, MAIN_REVISION, "speech_clean/test-*.parquet"),
    "noise_train": (MAIN_REPO, MAIN_REVISION, "speechless_noisy/train-*.parquet"),
    "noise_validation": (MAIN_REPO, MAIN_REVISION, "speechless_noisy/validation-*.parquet"),
    "mixed_test": (MIXED_REPO, MIXED_REVISION, "speech_noisy_mixed/test-*.parquet"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "capped", "full"), default="pilot")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data_vibravox" / "raw")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-download-gib", type=float, default=50.0)
    return parser.parse_args()


def _download(repo: str, revision: str, filename: str, raw_dir: Path) -> Path:
    destination = raw_dir / repo.split("/")[-1] / filename
    if destination.exists():
        print(f"CACHED {filename}", flush=True)
        return destination
    print(f"DOWNLOAD {filename}", flush=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision, repo_type="dataset", local_dir=destination.parents[len(filename.split('/')) - 1]))


def _capped_jobs(raw_dir: Path, max_gib: float):
    api = HfApi()
    repo_files = {}
    for repo, revision in ((MAIN_REPO, MAIN_REVISION), (MIXED_REPO, MIXED_REVISION)):
        info = api.dataset_info(repo, revision=revision, files_metadata=True)
        repo_files[repo] = {item.rfilename: int(item.size or 0) for item in info.siblings}
    limit = int(max_gib * 2**30)
    existing = {path: path.stat().st_size for path in raw_dir.rglob("*.parquet")}
    selected = {}
    total = 0

    def add(group, repo, revision, filename):
        nonlocal total
        size = repo_files[repo][filename]
        selected.setdefault(group, []).append((repo, revision, filename))
        total += size

    internal_validation = max_gib <= 15
    clean_test_count = 4 if internal_validation else 30
    mixed_test_count = 2 if internal_validation else 16
    for filename in sorted(path for path in repo_files[MAIN_REPO] if path.startswith("speech_clean/test-"))[:clean_test_count]:
        add("clean_test", MAIN_REPO, MAIN_REVISION, filename)
    for filename in sorted(path for path in repo_files[MIXED_REPO] if path.startswith("speech_noisy_mixed/test-"))[:mixed_test_count]:
        add("mixed_test", MIXED_REPO, MIXED_REVISION, filename)
    if not internal_validation:
        for filename in sorted(path for path in repo_files[MAIN_REPO] if path.startswith("speech_clean/validation-"))[:8]:
            add("clean_validation", MAIN_REPO, MAIN_REVISION, filename)
        for filename in sorted(path for path in repo_files[MAIN_REPO] if path.startswith("speechless_noisy/validation-"))[:2]:
            add("noise_validation", MAIN_REPO, MAIN_REVISION, filename)
    clean_train = sorted(path for path in repo_files[MAIN_REPO] if path.startswith("speech_clean/train-"))
    noise_train = sorted(path for path in repo_files[MAIN_REPO] if path.startswith("speechless_noisy/train-"))
    for clean_file, noise_file in zip(clean_train, noise_train):
        pair_size = repo_files[MAIN_REPO][clean_file] + repo_files[MAIN_REPO][noise_file]
        if total + pair_size > limit:
            break
        add("clean_train", MAIN_REPO, MAIN_REVISION, clean_file)
        add("noise_train", MAIN_REPO, MAIN_REVISION, noise_file)
    def unselected_bytes():
        names = {(repo, filename) for entries in selected.values() for repo, _, filename in entries}
        return sum(size for path, size in existing.items() if not any(path == raw_dir / repo.split("/")[-1] / filename for repo, filename in names))

    unselected_existing = unselected_bytes()
    if total > limit:
        raise RuntimeError("selected shards exceed download cap")
    print(f"capped_download_gib={total / 2**30:.3f} prunable_existing_gib={unselected_existing / 2**30:.3f} cap_gib={max_gib} internal_validation={internal_validation}", flush=True)
    return selected


def _jobs(mode: str, raw_dir: Path, max_gib: float = 50.0):
    if mode == "pilot":
        return PILOT_FILES
    if mode == "capped":
        return _capped_jobs(raw_dir, max_gib)
    repo_cache = {}
    jobs = {}
    for name, (repo, revision, pattern) in FULL_PATTERNS.items():
        if repo not in repo_cache:
            repo_cache[repo] = list_repo_files(repo, repo_type="dataset", revision=revision)
        matches = sorted(path for path in repo_cache[repo] if Path(path).match(pattern))
        if not matches:
            raise RuntimeError(f"no files match {pattern}")
        jobs[name] = [(repo, revision, path) for path in matches]
    return jobs


def _records(output_dir: Path, group: str, index: dict) -> list:
    records = []
    for entry in index[group]:
        with (output_dir / entry["shard"] / "meta.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        record = dict(metadata["records"][entry["row"]])
        record["shard"] = entry["shard"]
        record["row"] = entry["row"]
        records.append(record)
    return records


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or PROJECT_ROOT / "data_vibravox" / f"prepared_{args.mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(args.mode, args.raw_dir, args.max_download_gib)
    if args.mode == "capped":
        selected_paths = {args.raw_dir / repo.split("/")[-1] / filename for entries in jobs.values() for repo, _, filename in entries}
        for path in args.raw_dir.rglob("*.parquet"):
            if path not in selected_paths:
                print(f"PRUNE {path}", flush=True)
                path.unlink()
    if args.mode in ("full", "capped"):
        pending = []
        for entries in jobs.values():
            for repo, revision, filename in entries:
                source = args.raw_dir / repo.split("/")[-1] / filename
                if not source.exists():
                    pending.append((repo, revision, filename))
        print(f"parallel_download_files={len(pending)} workers=4", flush=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(_download, repo, revision, filename, args.raw_dir): filename for repo, revision, filename in pending}
            completed = 0
            for future in as_completed(futures):
                future.result()
                completed += 1
                print(f"DOWNLOADED {completed}/{len(pending)}: {futures[future]}", flush=True)
    index = {
        "mode": args.mode,
        "main_revision": MAIN_REVISION,
        "mixed_revision": MIXED_REVISION,
        "air_sensor": AIR_SENSOR,
        "vpu_sensor": VPU_SENSOR,
        "sample_rate": args.sample_rate,
    }
    group_records = {}
    for group, entries in jobs.items():
        index[group] = []
        group_records[group] = []
        for repo, revision, filename in entries:
            source = args.raw_dir / repo.split("/")[-1] / filename
            if not source.exists():
                source = _download(repo, revision, filename, args.raw_dir)
            shard_name = f"{group}_{source.stem}"
            shard_dir = output_dir / shard_name
            if not cache_is_valid(shard_dir, source, AIR_SENSOR, VPU_SENSOR, args.sample_rate, revision):
                print(f"PROCESS {group}/{source.name}", flush=True)
                (shard_dir / "meta.json").unlink(missing_ok=True)
                records = process_parquet(source, shard_dir, AIR_SENSOR, VPU_SENSOR, args.sample_rate, revision)
            else:
                with (shard_dir / "meta.json").open(encoding="utf-8") as handle:
                    records = json.load(handle)["records"]
                print(f"PROCESSED {group}/{source.name}", flush=True)
            for row, record in enumerate(records):
                index[group].append({"shard": shard_name, "row": row})
                group_records[group].append(record)
            print(f"GROUP {group}: {len(index[group])} records", flush=True)

    internal_validation = args.mode == "capped" and args.max_download_gib <= 15
    if internal_validation:
        validation_speakers = {
            speaker for speaker in {record["speaker_id"] for record in group_records["clean_train"]}
            if int(hashlib.sha256(speaker.encode()).hexdigest(), 16) % 5 == 0
        }
        for clean_group, noise_group in (("clean_train", "noise_train"),):
            for target_group, predicate in (("clean_validation", lambda record: record["speaker_id"] in validation_speakers), (clean_group, lambda record: record["speaker_id"] not in validation_speakers)):
                kept = [(entry, record) for entry, record in zip(index[clean_group], group_records[clean_group]) if predicate(record)]
                index[target_group] = [entry for entry, _ in kept]
                group_records[target_group] = [record for _, record in kept]
            kept = [(entry, record) for entry, record in zip(index[noise_group], group_records[noise_group]) if record["speaker_id"] in validation_speakers]
            index["noise_validation"] = [entry for entry, _ in kept]
            group_records["noise_validation"] = [record for _, record in kept]
            kept = [(entry, record) for entry, record in zip(index[noise_group], group_records[noise_group]) if record["speaker_id"] not in validation_speakers]
            index[noise_group] = [entry for entry, _ in kept]
            group_records[noise_group] = [record for _, record in kept]

    if args.mode in ("pilot", "capped"):
        noise_speakers = {record["speaker_id"] for record in group_records["noise_train"]}
        kept = [(entry, record) for entry, record in zip(index["clean_train"], group_records["clean_train"]) if record["speaker_id"] in noise_speakers]
        index["clean_train"] = [entry for entry, _ in kept]
        group_records["clean_train"] = [record for _, record in kept]
        validation_noise_speakers = {record["speaker_id"] for record in group_records["noise_validation"]}
        kept = [(entry, record) for entry, record in zip(index["clean_validation"], group_records["clean_validation"]) if record["speaker_id"] in validation_noise_speakers]
        index["clean_validation"] = [entry for entry, _ in kept]
        group_records["clean_validation"] = [record for _, record in kept]
        if args.mode in ("pilot", "capped"):
            clean_keys = {(record["speaker_id"], record["sentence_id"]) for record in group_records["clean_test"]}
            kept = [(entry, record) for entry, record in zip(index["mixed_test"], group_records["mixed_test"]) if (record["speaker_id"], record["sentence_id"]) in clean_keys]
            index["mixed_test"] = [entry for entry, _ in kept]
            group_records["mixed_test"] = [record for _, record in kept]

    train_records = group_records["clean_train"]
    index["normalization"] = {
        "target_rms": 0.08,
        "air_source_rms": float(np.median([record["air_rms"] for record in train_records])),
        "vpu_source_rms": float(np.median([record["vpu_rms"] for record in train_records])),
    }
    clean_test = _records(output_dir, "clean_test", index)
    mixed_test = _records(output_dir, "mixed_test", index)
    paired = join_references(mixed_test, clean_test, require_audio=False, allow_extra_clean=args.mode == "capped")
    speaker_splits = {
        "train": sorted({record["speaker_id"] for record in group_records["clean_train"] + group_records["noise_train"]}),
        "validation": sorted({record["speaker_id"] for record in group_records["clean_validation"] + group_records["noise_validation"]}),
        "test": sorted({record["speaker_id"] for record in mixed_test}),
    }
    overlap = audit_speaker_splits(speaker_splits)
    hash_groups = {group: {record["air_sha256"] for record in records} for group, records in group_records.items()}
    content_overlap = {}
    group_names = list(hash_groups)
    for position, left in enumerate(group_names):
        for right in group_names[position + 1 :]:
            common = sorted(hash_groups[left] & hash_groups[right])
            if common:
                content_overlap[f"{left}:{right}"] = len(common)
    if content_overlap:
        raise ValueError(f"audio content leakage: {content_overlap}")
    download_bytes = sum((args.raw_dir / repo.split("/")[-1] / filename).stat().st_size for entries in jobs.values() for repo, _, filename in entries)
    report = {
        "mode": args.mode,
        "download_bytes": download_bytes,
        "download_gib": download_bytes / 2**30,
        "download_limit_gib": args.max_download_gib if args.mode == "capped" else None,
        "validation_method": "internal_speaker_split" if internal_validation else "official_validation",
        "counts": {group: len(records) for group, records in group_records.items()},
        "speakers": {name: len(values) for name, values in speaker_splits.items()},
        "speaker_overlap": overlap,
        "content_overlap": content_overlap,
        "test_noisy_count": len(mixed_test),
        "test_reference_count": len(paired),
        "test_pairing": "speaker_id+sentence_id",
        "normalization": index["normalization"],
    }
    _write_json_atomic(output_dir / "index.json", index)
    _write_json_atomic(output_dir / "data_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
