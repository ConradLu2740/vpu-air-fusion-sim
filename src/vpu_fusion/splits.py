import hashlib
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def _rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def _source_hash(sample: Dict[str, object]) -> str:
    audio = sample.get("dry_clean")
    if audio is None:
        raise ValueError("dry_clean is required for hash-based splitting")
    return hashlib.sha256(audio.tobytes()).hexdigest()


def _split_by_hash(
    samples: Sequence[Dict[str, object]],
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    hashes = sorted({_source_hash(sample) for sample in samples}, key=lambda value: _rank(value, seed))
    validation_count = max(1, int(len(hashes) * validation_fraction))
    test_count = max(1, int(len(hashes) * test_fraction))
    train_count = len(hashes) - validation_count - test_count
    if train_count < 1:
        raise ValueError("not enough unique utterances for train/validation/test split")
    groups = (
        set(hashes[:train_count]),
        set(hashes[train_count:train_count + validation_count]),
        set(hashes[train_count + validation_count:]),
    )
    return tuple([sample for sample in samples if _source_hash(sample) in group] for group in groups)


def split_samples_by_voice(
    samples: Sequence[Dict[str, object]],
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("invalid split fractions")
    by_voice = defaultdict(list)
    for sample in samples:
        by_voice[str(sample.get("source_voice", "custom"))].append(sample)
    if len(by_voice) == 1:
        return _split_by_hash(samples, validation_fraction, test_fraction, seed)
    if len(by_voice) < 3:
        raise ValueError("voice-disjoint splitting requires at least three source voices")

    voices = sorted(by_voice, key=lambda value: _rank(value, seed))
    validation_count = max(1, int(len(voices) * validation_fraction))
    test_count = max(1, int(len(voices) * test_fraction))
    while len(voices) - validation_count - test_count < 1:
        if test_count > 1:
            test_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            raise ValueError("not enough source voices for train/validation/test split")
    validation_voices = set(voices[:validation_count])
    test_voices = set(voices[validation_count:validation_count + test_count])
    train_voices = set(voices[validation_count + test_count:])
    return (
        [sample for sample in samples if sample.get("source_voice", "custom") in train_voices],
        [sample for sample in samples if sample.get("source_voice", "custom") in validation_voices],
        [sample for sample in samples if sample.get("source_voice", "custom") in test_voices],
    )
