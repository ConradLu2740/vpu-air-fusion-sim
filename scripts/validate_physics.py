import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vpu_fusion.physics import (
    PhysicsParams,
    air_path,
    apply_bluetooth_channel,
    apply_global_snr,
    bone_path,
    chatter_noise,
    echo_path,
    room_impulse_response,
    sample_physics_params,
    traffic_noise,
    wind_noise,
)


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _rt60_db(impulse: np.ndarray, sr: int) -> float:
    energy = np.square(impulse)
    schroeder = np.cumsum(energy[::-1])[::-1]
    schroeder = np.maximum(schroeder, 1e-20)
    db = 10 * np.log10(schroeder / schroeder[0])
    indices = np.flatnonzero(db <= -60)
    _assert(indices.size > 0, "RT60 curve did not reach -60 dB")
    return float(indices[0] / sr)


def _reverb_direct_ratio(impulse: np.ndarray) -> float:
    direct = float(impulse[0] ** 2)
    reverb = float(np.sum(impulse[1:] ** 2))
    return reverb / (direct + 1e-12)


def _vpu_metrics(bone: np.ndarray, sr: int, params: PhysicsParams) -> tuple[float, int]:
    spectrum = np.abs(np.fft.rfft(bone))
    frequencies = np.fft.rfftfreq(len(bone), 1 / sr)
    cutoff_index = int(np.argmin(np.abs(frequencies - params.bone_cutoff)))
    reference = float(np.max(spectrum[1:100]))
    cutoff_ratio = float(spectrum[cutoff_index] / (reference + 1e-12))
    expected_delay = int(round(params.bone_delay_ms * sr / 1000))
    peak_index = int(np.argmax(np.abs(bone[: expected_delay + 8])))
    return cutoff_ratio, peak_index


def _check_params(params: PhysicsParams) -> None:
    _assert(0 <= params.wind_speed <= 15, "wind speed out of range")
    _assert(0.2 <= params.rt60 <= 0.8, "RT60 out of range")
    _assert(0.3 <= params.drr <= 0.8, "DRR out of range")
    _assert(1500 <= params.bone_cutoff <= 3000, "bone cutoff out of range")
    _assert(0.5 <= params.bone_delay_ms <= 3.0, "bone delay out of range")
    _assert(0.6 <= params.bone_coupling <= 1.2, "bone coupling out of range")
    _assert(0.1 <= params.mic_distance <= 0.5, "mic distance out of range")
    _assert(-6 <= params.ear_gain_db <= 6, "ear gain out of range")
    _assert(0.4 <= params.vpu_contact <= 1.0, "VPU contact out of range")


def main() -> None:
    sr = 16000
    rng = np.random.default_rng(7)
    params = PhysicsParams(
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

    impulse = room_impulse_response(sr, params, rng)
    measured_rt60 = _rt60_db(impulse, sr)
    measured_drr = _reverb_direct_ratio(impulse)
    _assert(abs(measured_rt60 - params.rt60) / params.rt60 < 0.2, f"RT60 mismatch: {measured_rt60}")
    _assert(abs(measured_drr - params.drr) / params.drr < 0.05, f"DRR mismatch: {measured_drr}")

    delta = np.zeros(sr)
    delta[0] = 1.0
    bone = bone_path(delta, sr, params, rng, add_mechanical=False)
    spectrum = np.abs(np.fft.rfft(bone))
    frequencies = np.fft.rfftfreq(len(bone), 1 / sr)
    cutoff_index = int(np.argmin(np.abs(frequencies - params.bone_cutoff)))
    reference = float(np.max(spectrum[1:100]))
    cutoff_ratio = float(spectrum[cutoff_index] / (reference + 1e-12))
    _assert(0.62 < cutoff_ratio < 0.80, f"VPU cutoff ratio unexpected: {cutoff_ratio}")
    expected_delay = int(round(params.bone_delay_ms * sr / 1000))
    peak_index = int(np.argmax(np.abs(bone[: expected_delay + 8])))
    _assert(expected_delay <= peak_index <= expected_delay + 4, f"VPU delay mismatch: {peak_index} vs {expected_delay}")
    pre_energy = float(np.sum(bone[:expected_delay] ** 2))
    total_energy = float(np.sum(bone**2))
    _assert(pre_energy / (total_energy + 1e-12) < 1e-5, "VPU response has pre-delay energy")

    wind_rms = []
    for speed in (2.0, 6.0, 12.0):
        wind_params = PhysicsParams(**{**params.__dict__, "wind_speed": speed})
        noise = wind_noise(sr, sr, wind_params, np.random.default_rng(11))
        wind_rms.append(float(np.sqrt(np.mean(np.square(noise)))))
    _assert(wind_rms[0] < wind_rms[1] < wind_rms[2], f"Wind RMS not monotonic: {wind_rms}")

    clean = rng.standard_normal(sr) * 0.1
    noise = rng.standard_normal(sr)
    noisy = apply_global_snr(clean, noise, 10.0)
    measured_snr = 20 * np.log10(np.sqrt(np.mean(clean**2)) / np.sqrt(np.mean(noisy**2)))
    _assert(abs(measured_snr - 10.0) < 0.1, f"SNR mismatch: {measured_snr}")

    short_clean = rng.standard_normal(1600) * 0.05
    delta_short = np.zeros(1600)
    delta_short[0] = 1.0
    for index in range(200):
        sampled = sample_physics_params(np.random.default_rng(1000 + index))
        _check_params(sampled)
        sampled_impulse = room_impulse_response(sr, sampled, np.random.default_rng(2000 + index))
        sampled_rt60 = _rt60_db(sampled_impulse, sr)
        _assert(abs(sampled_rt60 - sampled.rt60) / sampled.rt60 < 0.2, "RT60 stress mismatch")
        _assert(abs(_reverb_direct_ratio(sampled_impulse) - sampled.drr) / sampled.drr < 0.05, "DRR stress mismatch")
        sampled_bone = bone_path(
            delta_short,
            sr,
            sampled,
            np.random.default_rng(3000 + index),
            add_mechanical=False,
        )
        cutoff_ratio, peak_index = _vpu_metrics(sampled_bone, sr, sampled)
        expected_delay = int(round(sampled.bone_delay_ms * sr / 1000))
        _assert(0.62 < cutoff_ratio < 0.80, "VPU cutoff stress mismatch")
        _assert(expected_delay <= peak_index <= expected_delay + 4, "VPU delay stress mismatch")
        for fn in (air_path, bone_path):
            y = fn(short_clean, sr, sampled, np.random.default_rng(3500 + index))
            _assert(len(y) == len(short_clean) and np.isfinite(y).all(), f"{fn.__name__} stress failure")
        for fn in (wind_noise, traffic_noise, chatter_noise):
            y = fn(len(short_clean), sr, sampled, np.random.default_rng(4000 + index))
            _assert(len(y) == len(short_clean) and np.isfinite(y).all(), f"{fn.__name__} stress failure")
        wind_values = []
        for speed in (2.0, 6.0, 12.0):
            wind_params = PhysicsParams(**{**sampled.__dict__, "wind_speed": speed})
            wind_values.append(float(np.sqrt(np.mean(wind_noise(1600, sr, wind_params, np.random.default_rng(5000 + index)) ** 2))))
        _assert(wind_values[0] < wind_values[1] < wind_values[2], "wind monotonic stress mismatch")
        reference = rng.standard_normal(1600) * 0.1
        base_noise = rng.standard_normal(1600)
        noisy = apply_global_snr(reference, base_noise, 10.0)
        measured = 20 * np.log10(np.sqrt(np.mean(reference**2)) / np.sqrt(np.mean(noisy**2)))
        _assert(abs(measured - 10.0) < 0.1, "SNR stress mismatch")

    low_gain = PhysicsParams(**{**params.__dict__, "ear_gain_db": -6.0})
    high_gain = PhysicsParams(**{**params.__dict__, "ear_gain_db": 6.0})
    low_air = air_path(short_clean, sr, low_gain, np.random.default_rng(61))
    high_air = air_path(short_clean, sr, high_gain, np.random.default_rng(61))
    gain_db = 20 * np.log10(np.sqrt(np.mean(high_air**2)) / np.sqrt(np.mean(low_air**2)))
    _assert(abs(gain_db - 12.0) < 0.1, f"ear gain mismatch: {gain_db}")

    low_contact = PhysicsParams(**{**params.__dict__, "vpu_contact": 0.4})
    high_contact = PhysicsParams(**{**params.__dict__, "vpu_contact": 1.0})
    low_bone = bone_path(short_clean, sr, low_contact, np.random.default_rng(62))
    high_bone = bone_path(short_clean, sr, high_contact, np.random.default_rng(62))
    _assert(np.sqrt(np.mean(low_bone**2)) < np.sqrt(np.mean(high_bone**2)), "VPU contact effect missing")

    far = np.zeros(1600)
    far[0] = 1.0
    echo = echo_path(far, sr, delay_ms=80.0, decay=0.35)
    _assert(int(np.argmax(np.abs(echo))) == int(0.08 * sr), "echo delay mismatch")
    bluetooth = apply_bluetooth_channel(far, sr, delay_ms=20.0, packet_loss=0.0)
    _assert(int(np.argmax(np.abs(bluetooth))) == int(0.02 * sr), "Bluetooth delay mismatch")

    print(f"PASS rt60={measured_rt60:.3f}s target={params.rt60:.3f}s")
    print(f"PASS reverb_direct_ratio={measured_drr:.3f} target={params.drr:.3f}")
    print(f"PASS vpu_cutoff_ratio={cutoff_ratio:.3f} target≈0.707")
    print(f"PASS vpu_delay={peak_index} samples target={expected_delay}")
    print(f"PASS wind_rms={[round(value, 4) for value in wind_rms]}")
    print(f"PASS global_snr={measured_snr:.3f}dB target=10.000dB")
    print(f"PASS ear_gain_db={gain_db:.3f} target=12.000")
    print("PASS vpu_contact_echo_bluetooth")
    print("PASS 200_parameter_sets_full_physics_checks")


if __name__ == "__main__":
    main()
