# VPU + Air Microphone Fusion

A Python research prototype for reducing call noise by fusing an air microphone with a VPU bone-conduction vibration sensor.

The project includes synthetic acoustic simulation, rule-based and neural fusion baselines, acoustic echo cancellation (AEC), low-latency streaming inference, and ONNX export.

## Status

- Python 3.10+
- 100 ms algorithmic latency
- 20 ms streaming blocks
- 4,961-parameter dual-channel CNN
- Streaming AEC with VPU double-talk detection and inactivity gating
- Real-time playback verified on Windows

No VPU hardware is currently available. Validation uses synthetic data, recorded Vibravox data, and WAV-based real-time simulation.

## Install

```bash
python -m pip install -e .
```

Optional playback and ONNX support:

```bash
python -m pip install -e '.[audio,onnx]'
```

## Quick start

Run the synthetic pipeline:

```bash
python scripts/run_demo.py --output-dir outputs_final
```

Train the 100 ms streaming model:

```bash
python scripts/train_low_latency.py --epochs 60
```

Run real-time AEC plus fusion:

```bash
python scripts/run_realtime.py \
  --air AIR.wav \
  --vpu VPU.wav \
  --far FAR.wav \
  --aec \
  --realtime \
  --play
```

Export and validate ONNX:

```bash
python scripts/export_onnx.py
```

## Project structure

- `src/vpu_fusion/physics.py`: acoustic paths, room reverb, noise, echo, and Bluetooth channel models.
- `src/vpu_fusion/synthesize.py`: dataset generation from source speech.
- `src/vpu_fusion/rules.py`: rule-based fusion baseline.
- `src/vpu_fusion/aec.py`: offline and streaming frequency-domain AEC.
- `src/vpu_fusion/model.py`: CNN, offline inference, streaming inference, and AEC wrapper.
- `src/vpu_fusion/train.py`: streaming-aware training and validation.
- `src/vpu_fusion/evaluate.py`: SI-SNR, STOI, PESQ, and spectral metrics.
- `src/vpu_fusion/vibravox.py`: real-data preparation.
- `src/vpu_fusion/onnx_runtime.py`: ONNX Runtime waveform inference.
- `scripts/`: training, evaluation, validation, export, and real-time entry points.
- `assets/`: 50 source WAV files.
- `docs/superpowers/`: design specifications and implementation plans.

Generated outputs are written to `outputs_*` directories and are not tracked.

## Validation

```bash
python scripts/validate_physics.py
python scripts/validate_aec.py
python scripts/validate_aec_fusion.py
python scripts/validate_streaming_aec.py
python scripts/validate_streaming.py --model outputs_low_latency/models/neural_fusion_100ms.pt --lookahead-ms 80
python scripts/validate_training.py
python -m compileall -q src scripts
```

The repository uses assertion-based validation scripts rather than a pytest suite.

## Reference results

| Metric | Result |
|---|---:|
| 100 ms model test SI-SNR | 14.950 dB |
| 520 ms baseline test SI-SNR | 14.993 dB |
| Gated AEC far-only ERLE | 36.877 dB |
| Gated AEC double-talk near-end SI-SNR | 21.252 dB |
| Real-time CPU p99 | 5.721 ms |
| ONNX Runtime waveform p99 | 1.481 ms |

## Limitations

- Vibravox uses temple vibration pickups, not the target Pill 2 ear-clip VPU.
- Real training data is limited and the downloaded raw dataset is not included.
- The physical model is not calibrated with target hardware.
- Device-side deployment requires VPU data access, firmware support, and a C/C++ or embedded inference port.
- Subjective listening tests are still needed for broader noise and speaker conditions.
