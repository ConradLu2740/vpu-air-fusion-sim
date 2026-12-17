# Repository Guidelines

## Project Structure & Module Organization

This is a Python 3.10+ research prototype for fusing air-microphone and VPU bone-conduction signals to reduce call noise.

- `src/vpu_fusion/` contains the package: `physics.py` models acoustic and VPU paths; `synthesize.py` builds datasets; `rules.py` provides the rule-based baseline; `aec.py` implements frequency-domain echo cancellation and causal VPU thresholding; `model.py`, `train.py`, and `evaluate.py` implement the neural pipeline; `quality.py` monitors VPU usability; `gating.py` implements the three-expert causal gate; `architectures.py` implements complex-mask and deep-filter Lite models; `splits.py` builds voice-disjoint synthetic splits; `vibravox.py` handles real-data preparation; `config.py` defines `SimConfig`.
- `scripts/` contains command-line entry points. Use `run_demo.py` for the synthetic pipeline and `validate_*.py` for regression checks.
- `hardware/earclip_bes2800hp/` contains the stage-0 BES2800HP ear-clip headset design package. Do not create pin-level schematics until the NDA datasheet, exact orderable part, and EVK are available.
- `assets/` stores 50 source WAV files, `clean_speech_0.wav` through `clean_speech_49.wav`.
- `docs/superpowers/` holds design specifications and implementation plans.
- `outputs_final/`, `outputs_real/`, `outputs_aec/`, and `outputs_low_latency/` contain generated audio, metrics, listening pages, and model checkpoints. Treat them as artifacts, not source.

## Build, Test, and Development Commands

Run commands from the repository root.

```bash
python -m pip install -e .
python scripts/run_demo.py --output-dir outputs_final
python scripts/train_low_latency.py --epochs 60
python scripts/benchmark_streaming.py
python scripts/export_onnx.py
python scripts/run_realtime.py --air AIR.wav --vpu VPU.wav --far FAR.wav --aec
python scripts/validate_physics.py
python scripts/validate_aec.py
python scripts/validate_aec_fusion.py
python scripts/validate_streaming_aec.py
python scripts/validate_streaming.py --model outputs_real/models/real_pretrain.pt
python scripts/validate_robustness.py
python scripts/validate_fusion_upgrades.py
python scripts/validate_vibravox.py
python scripts/validate_training.py
python -m compileall -q src scripts
```

Install dependencies from `pyproject.toml`. `run_demo.py` generates synthetic data, trains VPU and no-VPU models, evaluates them, and writes artifacts. Validation covers physics, AEC gating, fusion, streaming, ONNX export, and data integrity. Playback and ONNX require the `audio` and `onnx` extras.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Follow existing type hints and keep CLI logic under `if __name__ == "__main__":`. No formatter or linter is configured, so match surrounding code and keep imports grouped.

## Testing Guidelines

There is no pytest or unittest suite and no coverage threshold. Regression checks use assertion-based scripts named `validate_<area>.py`. Run the checks relevant to your change, then run `compileall`; run `run_demo.py` when changing synthesis, training, or inference.

## Commit & Pull Request Guidelines

Use short imperative commit subjects and keep each change focused. Pull requests should state the purpose, list commands and results, link related issues, and disclose changes to datasets, checkpoints, or generated artifacts. Include screenshots when changing `listening.html`.

## Security & Configuration Tips

Do not commit credentials or large downloaded datasets. Vibravox preparation pins dataset revisions and supports a 10 GiB cap:

```bash
python scripts/prepare_vibravox.py --mode capped --max-download-gib 10
```

Raw `data_vibravox/` data is intentionally absent. Avoid hand-editing files under `outputs_final/` or `outputs_real/`; regenerate them with the corresponding scripts.
