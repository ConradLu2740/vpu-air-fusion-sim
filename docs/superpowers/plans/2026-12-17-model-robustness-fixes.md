# 模型鲁棒性修复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 修复 VPU 失效兜底、合成 VPU 噪声、声音泄漏、非因果 VPU 阈值和输入增益敏感度。

**Architecture:** 新增质量监测、划分和归一化模块，在数据生成、训练和实时推理链路中接入；现有 checkpoint 保留。

**Tech Stack:** Python 3.10+、NumPy、SciPy、PyTorch、现有 assertion-based 验证脚本。

**Spec:** `docs/superpowers/specs/2026-12-17-model-robustness-design.md`

## Global Constraints

- 不新增依赖。
- 不覆盖现有 `outputs_*/models/*.pt`。
- 保持现有公开函数签名兼容，新参数使用默认值。
- 所有新行为由 `scripts/validate_robustness.py` 覆盖。

## Review Focus

- VPU 长时间静音、削波或常量信号时必须判定不可用。
- VPU 从不可用恢复可用后，引擎必须自动恢复双通道推理。
- 单声音自定义数据必须能划分且同一语句不跨集合。
- 自适应 VPU 阈值对相同前缀必须给出相同决策，不能读取未来块。
- 增益归一化必须恢复输出响度，不能改变相对 air/VPU 通道增益。

---

### Task 1: VPU 质量监测与 air-only 兜底

**Files:**
- Create: `src/vpu_fusion/quality.py`
- Modify: `src/vpu_fusion/streaming.py`
- Modify: `scripts/run_realtime.py`
- Test: `scripts/validate_robustness.py`

**Interfaces:**
- `VpuQualityMonitor(block_size: int, min_rms: float = 1e-4, silence_blocks: int = 5, clip_threshold: float = 0.999)`
- `VpuQualityMonitor.update(block: np.ndarray) -> dict`
- `StreamingFusionEngine(..., vpu_monitor: Optional[VpuQualityMonitor] = None, air_only_fallback: bool = True)`

- [x] 写失败测试：静音 5 块后 `usable=False`；削波块 `usable=False`；恢复非静音后 `usable=True`。
- [x] 运行 `python scripts/validate_robustness.py --only quality`，确认因模块缺失失败。
- [x] 实现 `VpuQualityMonitor`。
- [x] 在 `StreamingFusionEngine._process` 中，当监测不可用时调用 `denoise_air_only(segment_air, config)`。
- [x] 在 `run_realtime.py` 创建并传入监测器。
- [x] 运行质量与兜底测试通过。

### Task 2: 合成 VPU 环境噪声

**Files:**
- Modify: `src/vpu_fusion/config.py`
- Modify: `src/vpu_fusion/synthesize.py`
- Test: `scripts/validate_robustness.py`

**Interfaces:**
- `SimConfig.vpu_noise_attenuation_db: float = 12.0`
- 合成样本新增 `vpu_clean` 与 `vpu_noise` 字段。

- [x] 写失败测试：固定物理参数下，`vpu_noise` 非零，且与 `noise` 高度相关；VPU 噪声 SNR 比 air 高约 12 dB。
- [x] 运行 `python scripts/validate_robustness.py --only sensor-noise`，确认失败。
- [x] 在 `generate_dataset` 中用 `apply_global_snr(vpu, base_noise, snr_db + vpu_noise_attenuation_db)` 生成 VPU 噪声。
- [x] 运行测试通过。

### Task 3: 按声音划分合成数据

**Files:**
- Create: `src/vpu_fusion/splits.py`
- Modify: `scripts/train_low_latency.py`
- Modify: `scripts/train_aec_finetune.py`
- Modify: `scripts/train_vibravox.py`
- Test: `scripts/validate_robustness.py`

**Interfaces:**
- `split_samples_by_voice(samples, validation_fraction=0.2, test_fraction=0.2, seed=42) -> tuple[list, list, list]`
- 多声音时按声音分组；单声音时回退到语句哈希划分。

- [x] 写失败测试：5 个声音的合成样本划分后，训练/验证/测试声音集合互不相交。
- [x] 写失败测试：单声音自定义样本回退划分后，同一 `utterance_id` 不跨集合。
- [x] 运行 `python scripts/validate_robustness.py --only splits`，确认失败。
- [x] 实现 `splits.py`。
- [x] 替换三个训练脚本中的哈希划分调用。
- [x] 运行测试通过。

### Task 4: 因果自适应 VPU 阈值

**Files:**
- Modify: `src/vpu_fusion/aec.py`
- Modify: `scripts/run_realtime.py`
- Test: `scripts/validate_robustness.py`

**Interfaces:**
- `AdaptiveVpuThreshold(block_ms: float = 20.0, history_blocks: int = 50, min_threshold: float = 1e-4)`
- `AdaptiveVpuThreshold.update(block_rms: float) -> tuple[bool, float]`
- `StreamingAEC.vpu_threshold` 接受 `float` 或 `AdaptiveVpuThreshold`。

- [x] 写失败测试：相同块序列的前缀决策与完整序列前缀一致。
- [x] 写失败测试：静音后出现语音块时激活，静音后释放。
- [x] 运行 `python scripts/validate_robustness.py --only threshold`，确认失败。
- [x] 实现 `AdaptiveVpuThreshold` 并接入 `StreamingAEC.push`。
- [x] `run_realtime.py` 改用自适应阈值，移除整段 `_vpu_threshold` 调用。
- [x] 运行测试通过。

### Task 5: 输入增益归一化与训练增广

**Files:**
- Modify: `src/vpu_fusion/config.py`
- Modify: `src/vpu_fusion/model.py`
- Modify: `src/vpu_fusion/onnx_runtime.py`
- Modify: `src/vpu_fusion/train.py`
- Test: `scripts/validate_robustness.py`

**Interfaces:**
- `SimConfig.gain_augmentation_db: float = 12.0`
- `apply_neural_fusion(..., normalize_gain: bool = True)`
- `OnnxFusion(..., normalize_gain: bool = True)`
- `FusionDataset(..., gain_augmentation_db: float = 0.0)`

- [x] 写失败测试：air/VPU 同乘 0.5 或 2 后，归一化推理的 SI-SNR 变化小于 0.05 dB。
- [x] 写失败测试：输出幅度按 air 输入增益恢复，相对 VPU/air 通道比例保持不变。
- [x] 写失败测试：增益增广在 ±12 dB 内，且 air、VPU、clean 同增益。
- [x] 运行 `python scripts/validate_robustness.py --only gain`，确认失败。
- [x] 实现稳健 RMS 公共增益归一化与输出恢复。
- [x] 在 `FusionDataset` 加入随机增益增广。
- [x] 运行测试通过。

### Task 6: 全量回归

- [x] 运行 `python scripts/validate_robustness.py`。
- [x] 运行 `python scripts/validate_physics.py`。
- [x] 运行 `python scripts/validate_aec.py`。
- [x] 运行 `python scripts/validate_streaming.py --model outputs_low_latency/models/neural_fusion_100ms.pt --lookahead-ms 80`。
- [x] 运行 `python scripts/validate_training.py`。
- [x] 运行 `python scripts/validate_vibravox.py`。
- [x] 运行 `python -m compileall -q src scripts`。
- [x] 检查 `git status --short`，确认只包含本任务文件。
