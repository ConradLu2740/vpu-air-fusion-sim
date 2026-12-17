# 交接文档：Hugging Face、架构图与模型鲁棒性修复

日期：2026-12-17

项目目录：`C:/ai-workspace/kimi/moondrop`

## 1. 本轮结论

- Hugging Face CLI 已配置持久登录，账号 `conradlu`，可直接执行 `hf upload`。
- 模型架构图已完成纯管线和 3D 板块两个版本。
- 模型缺陷分析已完成，并落地 5 项鲁棒性修复。
- 新增回归脚本 `scripts/validate_robustness.py`，5/5 通过。
- 现有 checkpoint 已按新数据口径重训覆盖，未提交 Git。

## 2. Hugging Face 状态

- CLI：`hf 1.16.1`
- 账号：`conradlu`
- Token 名称：`kimi-code-cli`
- 权限：Write
- Token 内容未写入文档或记忆。
- 已创建公开模型仓库 `conradlu/vpu-air-fusion` 并上传 `hf_pack/`，当前提交 `d8f5cead82564eac9dc3260f4f12c23889b6e905`。旧仓库 `conradlu/vpu-air-fusion-100ms` 已删除。
- GitHub 部署源码已推送到 `main`，提交 `a83adab64b9d8000b595b51e6fec491b2958889a`，包含鲁棒性修复、ONNX 输出形状修复和 HF 下载推理示例。

后续上传命令示例：

```bash
hf repos create conradlu/vpu-air-fusion --type model --public
hf upload conradlu/vpu-air-fusion ./hf_pack .
```

上传包已补 MIT `LICENSE`、模型卡和 Vibravox 引用。

## 3. 模型架构图

文件：

- `docs/superpowers/model_architecture.png`
- `docs/superpowers/model_architecture.svg`
- `docs/superpowers/model_architecture_3d.png`
- `docs/superpowers/model_architecture_3d.svg`

口径：

- 纯管线版只保留模块和数据流。
- 3D 版用立体板块表示处理模块，输入输出保留扁平卡片。
- 虚线从 STFT 上方绕到 Multiply，表示气导麦复数频谱旁路。
- 实线从 ISTFT 先向下，再横向接到 Enhanced Air Waveform。
- 用户偏好架构图不堆指标、训练超参数和模型版本编号。

## 4. 模型缺陷分析结论

高优先级问题：

1. VPU 失效无兜底。54 条合成测试扰动实验中，VPU 置零使 SI-SNR 从 14.997 降到 4.200 dB，下降 10.797 dB，54/54 条退化。
2. 合成 VPU 数据过干净。旧 `synthesize.py` 只给 air 加环境噪声，VPU 保持 `bone_path` 输出；真实 Vibravox 给两路都加噪。
3. 合成测试集存在声音泄漏。5 个 TTS 声音中，4 个同时出现在旧训练集和测试集。
4. 实时 VPU 阈值非因果。旧 `run_realtime.py` 用整段 VPU 计算 `_vpu_threshold`。

其他问题：

- 输入增益无归一化。增益减半平均 SI-SNR 下降 0.255 dB，66.7% 样本退化。
- 掩码范围 0.05 到 1.0，只能衰减，不能重建被噪声覆盖的语音。
- 真实测试 3/21 名说话人平均退化为负，最小 -1.133 dB。
- AEC 微调在真实 demo 回放中未单独改善，主要增益来自 VPU 静音门控。
- 训练缺少随机裁剪、增益、音高、语速和丢包增广。

## 5. 已完成的鲁棒性修复

### 5.1 VPU 质量监测与 air-only 兜底

新增 `src/vpu_fusion/quality.py`：

- `VpuQualityMonitor` 按块检测静音、削波和常量信号。
- `StreamingFusionEngine` 新增 `vpu_monitor` 和 `air_only_fallback`。
- VPU 不可用时调用现有 `denoise_air_only`。
- `scripts/run_realtime.py` 默认启用监测器。

### 5.2 合成 VPU 环境噪声

`SimConfig` 新增：

```python
vpu_noise_attenuation_db: float = 12.0
```

`generate_dataset` 为 VPU 生成与 air 同源、衰减 12 dB 的环境噪声，并新增样本字段：

- `vpu_clean`
- `vpu_noise`

`save_sample` 会同步保存这两路 WAV。

### 5.3 按声音划分数据

新增 `src/vpu_fusion/splits.py`：

- `split_samples_by_voice` 按 `source_voice` 确定性划分。
- 5 个 TTS 声音按 3/1/1 分到训练、验证、测试。
- 单声音自定义数据回退到语句哈希划分。

已接入：

- `scripts/run_demo.py`
- `scripts/train_low_latency.py`
- `scripts/train_aec_finetune.py`
- `scripts/train_vibravox.py`

新 checkpoint 记录：

- `split_method`
- `split_voices`

基线模型划分口径不兼容时会报错；旧 checkpoint 缺少元数据时给出警告。

### 5.4 因果自适应 VPU 阈值

`src/vpu_fusion/aec.py` 新增 `AdaptiveVpuThreshold`：

- 只使用当前和历史块。
- 维护最近 50 块 RMS 历史。
- 根据噪声底和峰值计算阈值。

`StreamingAEC.vpu_threshold` 兼容原来的浮点阈值和新的自适应对象。

`run_realtime.py` 已改用自适应阈值。

### 5.5 增益归一化与增广

推理侧：

- `apply_neural_fusion` 新增 `normalize_gain=True`。
- 使用 air 的 20 ms 帧 RMS 第 90 百分位估计公共增益。
- air 和 VPU 同除公共增益，保持相对通道比例。
- 输出乘回公共增益，恢复原始响度。
- `OnnxFusion` 同步实现。

训练侧：

- `SimConfig.gain_augmentation_db=12.0`。
- `FusionDataset` 对 air、VPU、clean 做同增益随机增广。
- 验证集不做增益增广。

## 6. 验证结果

以下命令均通过：

```bash
python scripts/validate_robustness.py
python scripts/validate_physics.py
python scripts/validate_aec.py
python scripts/validate_aec_fusion.py
python scripts/validate_streaming_aec.py
python scripts/validate_streaming.py --model outputs_low_latency/models/neural_fusion_100ms.pt --lookahead-ms 80
python scripts/validate_training.py
python scripts/validate_vibravox.py
python -m compileall -q src scripts
```

额外验证：

- `scripts/export_onnx.py`：CNN 最大绝对差约 `2.1e-6`，波形相对 L2 约 `1.6e-7`。
- `scripts/run_realtime.py`：WAV 分块回放通过，输出 101,760 个采样点，全部有限，峰值约 0.339。
- `scripts/run_demo.py --utterances 5 --epochs 1`：通过，训练/验证/测试声音不交叉。
- `scripts/train_low_latency.py --epochs 1`：使用同一声音划分的 520 ms 基线，通过。
- `scripts/train_aec_finetune.py --epochs 1`：通过，基线划分元数据校验通过。

所有冒烟测试临时产物已删除。

## 7. 当前遗留问题

- 现有 checkpoint 已按新数据口径重训覆盖。
- README 参考指标已标注为鲁棒性修改前结果，重训后需要刷新。
- 实时入口有冷启动：首次推理约 1.3 至 1.6 s。无 pacing 时稳态 p99 约 2.9 ms；`--realtime` 会把冷启动计入 20 ms 超时。
- AEC 延时估计仍读取前 1.5 s 音频，真正在线采集时需要初始校准或因果估计。
- 当前实时入口仍是 WAV 分块回放，不是麦克风实时采集。
- 公开 Hugging Face 仓库已补 MIT 许可证、模型卡和数据引用。

## 8. 建议下一步

1. 520 ms 基线和 100 ms 模型已按新数据口径重训。
2. 合成测试和 README 指标已刷新；Vibravox 真实测试可在后续复跑。
3. 增加 VPU 损坏、丢包、低 SNR 和主观听音测试。
4. 在实时计时前做模型 warm-up，避免冷启动污染延迟统计。
5. 补真实麦克风采集和因果 AEC 延时估计。
6. MIT 许可证和模型卡已完成，模型已上传 Hugging Face。

## 9. 工作区状态

- Git 仅有初始提交 `d26f625`。
- 本轮未提交 Git。
- 工作区原有未提交内容需保留：`hardware/`、`scripts/calibrate_earclip.py`、`scripts/validate_earclip.py`、`交接文档-2026-12-15-当日工作总结与下一步.md`。
- 本轮新增和修改文件已列在 `git status --short` 中。

## 10. 记忆位置

- 全局记忆：`C:/Users/13906/.kimi-code/MEMORY.md` 第 8 节已追加 2026-12-17 更新。
- Mnemon 已保存缺陷分析、修复内容和验证结果。

## 11. 鲁棒性 v2 模型改进

- 用户批准改进高 SNR 退化、VPU 反效果、掩码重建能力和整体训练/推理框架，暂不做硬件校准与 NPU 量化移植。
- 新增高 SNR 样本加权、原始气导 SI-SNR 回归惩罚、可调频谱损失、25% VPU dropout/损坏增广和 air-only 教师一致性损失。
- 新增 `VpuFusionConfidence` 置信度门控，可由 `run_realtime.py --vpu-confidence-gate` 启用。
- `FusionNet` 新增 `mask_max` 参数。标准掩码 `1.0` 优于扩展掩码 `2.0`，因此选择标准掩码候选。
- 候选模型 `outputs_robust_v2_mask1` 已替换 `outputs_low_latency`。测试平均 SI-SNR 14.933904 dB，原始气导退化 6/180，VPU 反效果 24/180；最差原始气导 delta -2.675872 dB，最差 VPU delta -7.754472 dB。
- 扩展掩码候选 `outputs_robust_v2_mask2` 平均 SI-SNR 14.835025 dB，原始气导退化 9/180，VPU 反效果 31/180，已排除。
- 置信度门控平均 SI-SNR 14.905649 dB，最差原始气导 delta 改善到 -2.362983 dB，保留为可选项。
- AEC、AEC+CNN、流式 AEC、流式、鲁棒性、训练和 compileall 验证均通过。ONNX 波形相对 L2 约 1.6e-7。
- 旧版模型和指标备份在 `outputs_backup/20261217-150256`。
- GitHub `main` 已推送，提交 `7162edfad129d191d33644c2c13994b40a7e3c57`。
- Hugging Face 已同步 13 个文件，提交 `47b7ac3e38359f8ff1266a51ae2f4e526ceaacf2`；从 HF 下载后的 ONNX 推理和流式 CLI 冒烟测试通过。
