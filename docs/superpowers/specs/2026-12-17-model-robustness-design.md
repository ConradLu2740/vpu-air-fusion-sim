# 模型鲁棒性修复设计

日期：2026-12-17

## 目标

修复模型分析中提出的 5 个问题：

1. VPU 质量检测与 air-only 兜底。
2. 合成 VPU 加入与真实数据一致的环境噪声。
3. 合成数据按声音划分，避免训练/测试声音泄漏。
4. 实时 VPU 阈值改为因果自适应。
5. 输入增益归一化和训练增益增广。

## 非目标

- 不重训或覆盖现有 checkpoint。
- 不修改 CNN 结构。
- 不修改硬件设计。
- 不引入新依赖。

## 方案选择

考虑过三种方案：

- 在各脚本内分散修改：改动快，但逻辑重复，难以测试。
- 建立小而专注的模块，再接入训练和实时链路：可测试、可复用。
- 先重训再修代码：会覆盖当前结果，且不利于定位回归。

采用第二种。

## 关键决定

- 新增 `src/vpu_fusion/quality.py`，实现因果 `VpuQualityMonitor`。
- 实时引擎默认使用 `denoise_air_only` 作为 VPU 不可用时的兜底。
- `SimConfig` 新增 `vpu_noise_attenuation_db=12.0` 和 `gain_augmentation_db=12.0`。
- 合成数据为 VPU 添加与 air 同源、衰减 12 dB 的环境噪声。
- 新增 `src/vpu_fusion/splits.py`，按 `source_voice` 确定性划分；单声音自定义数据回退到语句哈希划分。
- `aec.py` 新增 `AdaptiveVpuThreshold`，只使用当前及历史块。
- `model.py` 新增输入增益归一化，使用 air 的稳健 RMS 估计公共增益，处理后恢复输出增益。
- 新增 `scripts/validate_robustness.py`，覆盖上述行为。

## 验收

- 新回归脚本通过。
- 现有 `validate_physics.py`、`validate_aec.py`、`validate_streaming.py`、`validate_training.py`、`validate_vibravox.py` 通过。
- `python -m compileall -q src scripts` 通过。
- 现有 checkpoint 文件不被修改。
