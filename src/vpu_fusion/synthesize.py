import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from .config import SimConfig
from .physics import (
    PhysicsParams,
    air_path,
    apply_global_snr,
    bone_path,
    chatter_noise,
    sample_physics_params,
    traffic_noise,
    wind_noise,
)


TTS_VOICES = (
    ("Microsoft Huihui Desktop", "zh-CN"),
    ("Microsoft Zira Desktop", "en-US"),
    ("Microsoft Kangkang", "zh-CN"),
    ("Microsoft Yaoyao", "zh-CN"),
    ("Microsoft Huihui", "zh-CN"),
)

TTS_TEXTS_ZH = (
    "今天天气很好，我们准备一起去公园散步。",
    "请把桌上的蓝色水杯递给我，谢谢。",
    "会议改到下午三点，请带上笔记本电脑。",
    "前面的路口左转，然后沿着河边一直走。",
    "这本书很有意思，我昨天一口气读完了。",
    "手机快没电了，我需要找一根充电线。",
    "周末我们打算去爬山，不知道天气怎么样。",
    "图书馆九点关门，请提前把书还回去。",
    "那只小狗追着黄色的球跑过了草地。",
    "请把最终文档发给我，我下班前查看。",
)

TTS_TEXTS_EN = (
    "Please pass me the blue cup on the table.",
    "The meeting moved to three o'clock this afternoon.",
    "Turn left at the next corner and keep walking.",
    "I finished the whole book yesterday evening.",
    "My phone is low on battery and needs charging.",
    "We plan to hike this weekend if weather allows.",
    "The library closes at nine, so return books early.",
    "A small dog chased a yellow ball across grass.",
    "Please send the final document before work ends.",
    "The train arrives at platform six in ten minutes.",
)


def _resize(x: np.ndarray, length: int) -> np.ndarray:
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x)))


def _normalize_rms(x: np.ndarray, target: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
    return x * (target / max(rms, 1e-8))


def _load_wav(path: Path, sr: int, duration: float) -> np.ndarray:
    x, native_sr = sf.read(path, always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float64)
    if native_sr != sr:
        divisor = np.gcd(native_sr, sr)
        x = signal.resample_poly(x, sr // divisor, native_sr // divisor)
    frame = max(1, int(0.02 * sr))
    envelope = np.sqrt(np.convolve(np.square(x), np.ones(frame) / frame, mode="same"))
    active = np.flatnonzero(envelope > max(1e-5, float(np.max(envelope)) * 0.02))
    if active.size:
        x = x[active[0] : active[-1] + 1]
    target = int(sr * duration)
    if len(x) > target:
        x = librosa.effects.time_stretch(x, rate=len(x) / target)
    return _resize(x, target)


def _windows_tts(path: Path, text: str, voice: str, rate: int) -> bool:
    safe_text = text.replace("'", "''")
    safe_voice = voice.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SelectVoice('{safe_voice}'); "
        f"$s.SetOutputToWaveFile('{path.as_posix()}'); "
        f"$s.Rate = {rate}; "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose()"
    )
    try:
        subprocess.run(
            ["pwsh", "-NoProfile", "-Command", script],
            check=True,
            capture_output=True,
            timeout=30,
        )
        return path.exists() and path.stat().st_size > 1000
    except (OSError, subprocess.SubprocessError):
        return False


def _synthetic_speech(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(length, dtype=np.float64)
    cursor = 0
    while cursor < length:
        syllable = min(int(rng.uniform(0.18, 0.42) * sr), length - cursor)
        local_t = np.arange(syllable) / sr
        f0 = rng.uniform(105, 190)
        phase = rng.uniform(0, 2 * np.pi)
        voiced = np.zeros(syllable)
        for harmonic in range(1, 18):
            voiced += np.sin(2 * np.pi * f0 * harmonic * local_t + phase) / harmonic
        envelope = np.sin(np.linspace(0, np.pi, syllable)) ** 1.4
        x[cursor : cursor + syllable] += voiced * envelope * rng.uniform(0.25, 0.55)
        cursor += syllable
        if cursor >= length:
            break
        pause = min(int(rng.uniform(0.05, 0.16) * sr), length - cursor)
        cursor += pause
    noise = rng.standard_normal(length)
    sos = signal.butter(3, [1800, 5200], btype="bandpass", fs=sr, output="sos")
    x += signal.sosfilt(sos, noise) * 0.015
    return _normalize_rms(x, 0.08)


def ensure_clean_speechs(
    config: SimConfig,
    input_wavs: Optional[Sequence[Path]] = None,
    cache_dir: Optional[Path] = None,
    count: int = 50,
) -> List[np.ndarray]:
    if input_wavs:
        return [
            _normalize_rms(_load_wav(Path(path), config.sample_rate, config.duration), config.speech_rms)
            for path in input_wavs
        ]
    if count < 1:
        raise ValueError("utterance count must be positive")
    speech: List[np.ndarray] = []
    for index in range(count):
        cache_path = cache_dir / f"clean_speech_{index}.wav" if cache_dir is not None else None
        if cache_path is not None and cache_path.exists():
            speech.append(
                _normalize_rms(_load_wav(cache_path, config.sample_rate, config.duration), config.speech_rms)
            )
            continue
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            voice, culture = TTS_VOICES[index % len(TTS_VOICES)]
            pool = TTS_TEXTS_ZH if culture.startswith("zh") else TTS_TEXTS_EN
            text = pool[(index // len(TTS_VOICES)) % len(pool)]
            rate = (-2, 0, 2)[index % 3]
            if not _windows_tts(cache_path, text, voice, rate):
                raise RuntimeError(f"TTS generation failed for {cache_path}")
            speech.append(
                _normalize_rms(_load_wav(cache_path, config.sample_rate, config.duration), config.speech_rms)
            )
            continue
        raise RuntimeError("cache_dir is required for TTS generation")
    return speech


def ensure_clean_speech(
    config: SimConfig,
    input_wav: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> np.ndarray:
    if input_wav is not None:
        return _normalize_rms(_load_wav(input_wav, config.sample_rate, config.duration), config.speech_rms)
    if cache_path is not None and cache_path.exists():
        return _normalize_rms(_load_wav(cache_path, config.sample_rate, config.duration), config.speech_rms)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        voice, culture = TTS_VOICES[0]
        pool = TTS_TEXTS_ZH if culture.startswith("zh") else TTS_TEXTS_EN
        if not _windows_tts(cache_path, pool[0], voice, 0):
            raise RuntimeError(f"TTS generation failed for {cache_path}")
        return _normalize_rms(_load_wav(cache_path, config.sample_rate, config.duration), config.speech_rms)
    raise ValueError("input_wav or cache_path is required")


def _default_physics() -> PhysicsParams:
    return PhysicsParams(
        wind_speed=8.0,
        rt60=0.5,
        drr=0.5,
        bone_cutoff=2200.0,
        bone_delay_ms=1.5,
        bone_coupling=1.0,
        mic_distance=0.25,
        ear_gain_db=0.0,
        vpu_contact=0.8,
    )


def _base_noise(
    noise_type: str,
    length: int,
    sr: int,
    params: PhysicsParams,
    rng: np.random.Generator,
) -> np.ndarray:
    if noise_type == "wind":
        return wind_noise(length, sr, params, rng)
    if noise_type == "traffic":
        return traffic_noise(length, sr, params, rng)
    if noise_type == "chatter":
        return chatter_noise(length, sr, params, rng)
    raise ValueError(f"Unknown noise type: {noise_type}")


def generate_dataset(
    config: SimConfig,
    input_wavs: Optional[Sequence[Path]] = None,
    cache_dir: Optional[Path] = None,
    utterance_count: int = 50,
    noise_realizations: int = 2,
    randomize_physics: bool = True,
) -> List[Dict[str, object]]:
    if noise_realizations < 1:
        raise ValueError("noise_realizations must be positive")
    clean_speechs = ensure_clean_speechs(
        config,
        input_wavs=input_wavs,
        cache_dir=cache_dir,
        count=utterance_count,
    )
    samples: List[Dict[str, object]] = []
    for utterance_id, clean in enumerate(clean_speechs):
        length = len(clean)
        for noise_index, noise_type in enumerate(config.noise_types):
            for realization_id in range(noise_realizations):
                rng = np.random.default_rng(
                    config.seed + utterance_id * 1_000_000 + noise_index * 10_000 + realization_id * 100
                )
                params = sample_physics_params(rng) if randomize_physics else _default_physics()
                air_clean = air_path(clean, config.sample_rate, params, rng)
                vpu_clean = bone_path(clean, config.sample_rate, params, rng)
                base_noise = _base_noise(noise_type, length, config.sample_rate, params, rng)
                for snr_db in config.snr_levels:
                    noise = apply_global_snr(air_clean, base_noise, snr_db)
                    vpu_noise = apply_global_snr(vpu_clean, base_noise, snr_db + config.vpu_noise_attenuation_db)
                    name = f"u{utterance_id}_{noise_type}_r{realization_id}_{snr_db:+g}dB"
                    if any(sample["name"] == name for sample in samples):
                        raise ValueError(f"Duplicate sample name: {name}")
                    samples.append(
                        {
                            "name": name,
                            "utterance_id": utterance_id,
                            "realization_id": realization_id,
                            "source_voice": "custom" if input_wavs else TTS_VOICES[utterance_id % len(TTS_VOICES)][0],
                            "source_language": "custom" if input_wavs else TTS_VOICES[utterance_id % len(TTS_VOICES)][1],
                            "source_rate": 0 if input_wavs else (-2, 0, 2)[utterance_id % 3],
                            "dry_clean": clean.astype(np.float32),
                            "clean": air_clean.astype(np.float32),
                            "air": (air_clean + noise).astype(np.float32),
                            "vpu": (vpu_clean + vpu_noise).astype(np.float32),
                            "vpu_clean": vpu_clean.astype(np.float32),
                            "vpu_noise": vpu_noise.astype(np.float32),
                            "noise": noise.astype(np.float32),
                            "snr_db": float(snr_db),
                            "noise_type": noise_type,
                            "physics": asdict(params),
                        }
                    )
    return samples


def save_sample(sample: Dict[str, object], path: Path, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for key in ("dry_clean", "clean", "air", "vpu", "vpu_clean", "vpu_noise", "noise"):
        sf.write(path / f"{sample['name']}_{key}.wav", np.asarray(sample[key]), sr)
