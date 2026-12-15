# 参数化物理模型 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用显式物理公式替换简化合成器，批量生成更多 VPU 与气导麦样本。

**Architecture:** 新增独立 `physics.py` 管理物理参数和公式；`synthesize.py` 负责组合语句、噪声和参数；`run_demo.py` 扩大默认数据规模并沿用现有训练评估流程。

**Tech Stack:** Python、NumPy、SciPy、SoundFile、PyTorch、Librosa。

**Spec:** `docs/superpowers/specs/2026-12-14-parameterized-physics-design.md`

## Global Constraints

- 16 kHz 单声道，离线处理。
- 不新增第三方依赖。
- 不做完整三维声学仿真。
- 项目没有既有测试，不新增测试脚手架；使用 `scripts/validate_physics.py` 和端到端演示验证。

## Review Focus

- RT60 冲击响应能量衰减偏差应在 20% 内。
- VPU 截止频率和延时应与参数一致。
- 风速增加时风噪 RMS 应单调增加。
- 全局 SNR 标签应与实测值一致。
- 随机物理参数不得导致 NaN、无限值或长度变化。

---

### Task 1: 物理参数与公式模块

**Files:**
- Create: `src/vpu_fusion/physics.py`
- Create: `scripts/validate_physics.py`

**Interfaces:**
- Produces: `PhysicsParams`、`sample_physics_params(rng)`、`room_impulse_response(...)`、`air_path(...)`、`bone_path(...)`、`wind_noise(...)`、`traffic_noise(...)`、`chatter_noise(...)`。

- [ ] 实现 `PhysicsParams` 和参数采样。
- [ ] 实现房间冲击响应、气导路径、VPU 骨骼路径和三类噪声。
- [ ] 实现 `scripts/validate_physics.py`，检查 RT60、VPU 截止、风噪单调性、SNR 和有限值。
- [ ] 运行 `python scripts/validate_physics.py`，所有检查通过。

### Task 2: 接入参数化合成器

**Files:**
- Modify: `src/vpu_fusion/synthesize.py`
- Modify: `scripts/run_demo.py`

**Interfaces:**
- Consumes: Task 1 的物理公式和参数。
- Produces: `generate_dataset(..., noise_realizations=3, randomize_physics=True)`，样本新增 `physics` 和 `realization_id` 字段。

- [ ] 让每条语句、每种噪声、每次实现采样一组物理参数，并在 SNR 扫描中复用。
- [ ] 用 `physics.py` 替换现有简化房间、VPU 和噪声生成。
- [ ] 给 `run_demo.py` 增加 `--noise-realizations`，默认 3；默认语句数改为 20，默认时长改为 3 秒。
- [ ] 运行 1 秒、3 条语句、1 次实现的烟雾演示，确认 9 组样本和完整训练评估流程。

### Task 3: 正式数据生成与验证

**Files:**
- Modify: `scripts/run_demo.py`
- Modify: `src/vpu_fusion/evaluate.py`

**Interfaces:**
- Consumes: Task 2 的参数化数据集。
- Produces: 540 组样本、按语句划分的训练/验证/测试、指标和音频。

- [ ] 运行 `python scripts/validate_physics.py`。
- [ ] 运行 `python scripts/run_demo.py --duration 3 --snr 0 10 20 --epochs 30 --utterances 20 --noise-realizations 3 --output-dir outputs_physics`。
- [ ] 确认训练/验证/测试样本数为 324/108/108，所有 WAV 为 48000 点且数值有限。
- [ ] 确认 `metrics.csv` 包含原始气导麦、规则法、神经融合和去 VPU 消融。
- [ ] 运行 `python -m compileall -q src scripts`。
