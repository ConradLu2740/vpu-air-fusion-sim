# WAVEN

**Weighted Air-VPU Enhancement Network**

A Python research prototype for reducing call noise by fusing an air microphone with a VPU bone-conduction vibration sensor.

The project includes synthetic acoustic simulation, rule-based and neural fusion baselines, acoustic echo cancellation (AEC), low-latency streaming inference, and ONNX export.

## Status

- Python 3.10+
- 100 ms algorithmic latency
- 20 ms streaming blocks
- 4,961-parameter dual-channel CNN
- Streaming AEC with VPU double-talk detection and inactivity gating
- Causal VPU quality monitoring with air-only fallback
- Voice-disjoint synthetic splits and VPU environment-noise augmentation
- Input gain normalization and training gain augmentation
- High-SNR regression penalty and VPU dropout training
- Optional VPU confidence gating with air-only fallback
- Real-time playback verified on Windows
- BES2800HP ear-clip hardware design is in stage 0: requirements, architecture, interface control, draft BOM, and supplier inquiry are documented under `hardware/earclip_bes2800hp/`

No VPU hardware is currently available. Validation uses synthetic data, recorded Vibravox data, and WAV-based real-time simulation.

## Install

```bash
python -m pip install -e .
```

Optional playback and ONNX support:

```bash
python -m pip install -e '.[audio,onnx]'
```

## Deploy the pretrained model

Download the 100 ms PyTorch checkpoint or ONNX mask estimator from Hugging Face:

```bash
hf download conradlu/waven-vpu-airmic neural_fusion_100ms.pt --local-dir models
hf download conradlu/waven-vpu-airmic deep_filter_lite.onnx --local-dir models
hf download conradlu/waven-vpu-airmic air_only.onnx --local-dir models
hf download conradlu/waven-vpu-airmic gate.onnx --local-dir models
```

Run waveform inference with aligned 16 kHz mono `air` and `vpu` arrays:

```python
from pathlib import Path

import numpy as np
import torch

from vpu_fusion.config import SimConfig, StreamingConfig
from vpu_fusion.model import FusionNet, apply_neural_fusion_streaming
from vpu_fusion.onnx_runtime import OnnxFusion

checkpoint = torch.load("models/neural_fusion_100ms.pt", map_location="cpu", weights_only=False)
config = SimConfig(**checkpoint["config"])
streaming = StreamingConfig(**checkpoint["streaming"])

model = FusionNet(in_channels=2)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
enhanced = apply_neural_fusion_streaming(
    np.asarray(air, dtype=np.float32),
    np.asarray(vpu, dtype=np.float32),
    model,
    config,
    chunk_ms=streaming.chunk_ms,
    history_ms=streaming.history_ms,
    lookahead_ms=streaming.lookahead_ms,
)

onnx_fusion = OnnxFusion(Path("models/fusion_cnn.onnx"), config)
enhanced_onnx = onnx_fusion(air, vpu)
```

The ONNX file contains the CNN mask estimator. `OnnxFusion` performs STFT, mask application, ISTFT, and gain normalization in the host process.

Run the streaming CLI with local WAV files:

```bash
python scripts/run_realtime.py \
  --air AIR.wav \
  --vpu VPU.wav \
  --model models/neural_fusion_100ms.pt \
  --device cpu
```

Add `--far FAR.wav --aec` to enable echo cancellation. Add `--vpu-confidence-gate` to fall back to air-only when VPU confidence is low. Add `--realtime` to pace 20 ms blocks and `--play` to monitor output through the default audio device.

## Quick start

Run the synthetic pipeline:

```bash
python scripts/run_demo.py --output-dir outputs_final
```

Train the 100 ms streaming model:

```bash
python scripts/train_low_latency.py --epochs 60
```

Run the three-expert gating and architecture experiments:

```bash
python scripts/train_gated_fusion.py --epochs-gate 20 --skip-finetune
python scripts/train_gated_fusion.py --gate-checkpoint outputs_gated_fusion/gate.pt --epochs-finetune 20
python scripts/train_gated_fusion.py --fusion-model outputs_deep_filter_lite_warm/model.pt --fusion-architecture deep_filter_lite --epochs-gate 20 --skip-finetune --output-dir outputs_gated_deep_filter
python scripts/evaluate_gate_policy.py
python scripts/train_gated_fusion.py --fusion-model outputs_deep_filter_lite_warm/model.pt --fusion-architecture deep_filter_lite --gate-checkpoint outputs_gated_deep_filter/gate.pt --skip-finetune --fusion-floor 0.5 --gate-temperature 0.15 --output-dir outputs_gated_deep_filter_auto
python scripts/export_upgrade_onnx.py --output-dir hf_pack_auto
python scripts/train_architectures.py --architecture complex_mask --epochs 60 --warm-start --output-dir outputs_complex_mask_warm
python scripts/train_architectures.py --architecture deep_filter_lite --epochs 60 --warm-start --output-dir outputs_deep_filter_lite_warm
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
- `src/vpu_fusion/aec.py`: offline and streaming frequency-domain AEC with causal adaptive VPU threshold.
- `src/vpu_fusion/model.py`: CNN, offline inference, streaming inference, gain normalization, and AEC wrapper.
- `src/vpu_fusion/quality.py`: causal VPU quality monitoring.
- `src/vpu_fusion/gating.py`: three-expert causal gate and gated streaming inference.
- `src/vpu_fusion/architectures.py`: complex-mask and deep-filter Lite models.
- `src/vpu_fusion/splits.py`: voice-disjoint synthetic data splitting.
- `src/vpu_fusion/train.py`: streaming-aware training, gain augmentation, and validation.
- `src/vpu_fusion/evaluate.py`: SI-SNR, STOI, PESQ, and spectral metrics.
- `src/vpu_fusion/vibravox.py`: real-data preparation.
- `src/vpu_fusion/onnx_runtime.py`: ONNX Runtime waveform inference.
- `scripts/`: training, evaluation, validation, export, and real-time entry points.
- `hardware/earclip_bes2800hp/`: stage-0 hardware requirements, architecture, interface control, draft BOM, mechanical/acoustic specification, risks, and supplier inquiry.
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
python scripts/validate_robustness.py
python scripts/validate_fusion_upgrades.py
python scripts/validate_training.py
python -m compileall -q src scripts
```

The repository uses assertion-based validation scripts rather than a pytest suite.

## Reference results

| Metric | Result |
|---|---:|
| 100 ms model test SI-SNR | 14.934 dB |
| 520 ms baseline test SI-SNR | 14.932 dB |
| 100 ms model test STOI | 0.9192 |
| 100 ms model test PESQ | 2.6169 |
| Gated AEC far-only ERLE | 36.877 dB |
| Gated AEC double-talk near-end SI-SNR | 21.252 dB |
| Real-time CPU p99 | 3.135 ms |
| ONNX Runtime waveform p99 | 6.105 ms |

Model results use the voice-disjoint split, VPU environment noise, gain augmentation, high-SNR weighting, regression penalty, VPU dropout, and air-only teacher consistency. The 100 ms model matches the 520 ms baseline in SI-SNR and is 0.011 higher in PESQ. AEC metrics use the existing gated-AEC validation; timing rows use the current 100 ms checkpoint.

## Fusion upgrade candidates

All candidates use the same 180-sample voice-disjoint synthetic test set and 100 ms streaming configuration.

| Candidate | Parameters | SI-SNR | STOI | PESQ | 20 dB SI-SNR | Worse than baseline |
|---|---:|---:|---:|---:|---:|---:|
| Current real-mask fusion | 4,961 | 14.934 dB | 0.91923 | 2.61686 | 22.137 dB | 0/180 |
| Frozen three-expert gate | 10,037 | 15.056 dB | 0.91944 | 2.59118 | 22.505 dB | 20/180 |
| Warm-started complex mask | 4,978 | 15.341 dB | 0.92193 | 2.65306 | 22.714 dB | 36/180 |
| Warm-started deep-filter Lite | 5,063 | 15.552 dB | 0.92479 | 2.71918 | 22.735 dB | 15/180 |
| Deep-filter Lite + frozen gate | 10,139 | 15.609 dB | 0.92500 | 2.71359 | 22.929 dB | 19/180 |
| Deep-filter Lite + automatic gate | 10,139 | 15.581 dB | 0.92492 | 2.71833 | 22.823 dB | 16/180 |

The frozen gate reduces raw-air regressions from 6/180 to 1/180. End-to-end expert fine-tuning reduced gated SI-SNR to 14.846 dB and is retained only as a negative control. The deep-filter Lite candidate has the strongest average metrics; the frozen gate has the smallest raw-air regression count. Combining deep-filter Lite with the frozen gate improves 20 dB SI-SNR from 22.735 to 22.929 dB and reduces raw-air regressions from 4/180 to 2/180, with small mean losses at 0 and 10 dB. The automatic gate uses `gate_temperature=0.15` and `fusion_floor=0.5`; relative to deep-filter Lite alone it changes 0 dB by -0.002 dB, 10 dB by +0.0003 dB, and 20 dB by +0.088 dB, with PESQ changing by -0.0008.

![Automatic three-expert fusion architecture](docs/superpowers/model_architecture_auto.png)

## Limitations

- Vibravox uses temple vibration pickups, not the target Pill 2 ear-clip VPU.
- Real training data is limited and the downloaded raw dataset is not included.
- The physical model is not calibrated with target hardware.
- Device-side deployment requires VPU data access, firmware support, and a C/C++ or embedded inference port.
- Subjective listening tests are still needed for broader noise and speaker conditions.

## License

MIT License. See `LICENSE`.
