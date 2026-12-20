# EyeGaze-EL

基于事件相机的视线估计研究代码。项目从眼部事件流估计瞳孔中心和视线方向，研究屏幕目标的运动、跟随延迟与人工标注误差如何影响训练。

## 从哪里开始

主要实现位于 [latent_v1](self_collected/2026-12-14/latent_v1)。模型使用截至预测时刻的 80 ms 和 320 ms 事件窗口，分别统计两个事件通道。训练时用隐状态估计跟随延迟和观测可靠性，学习个人角度偏移与异方差不确定性，逐步提高真实样本占比。在线推理接口只接收新事件和时间戳，初始化时需提供权重与相机标定参数。

| 模块 | 入口 |
| --- | --- |
| 状态估计与训练 | [latent.py](self_collected/2026-12-14/latent_v1/latent.py) · [model.py](self_collected/2026-12-14/latent_v1/model.py) · [train.py](self_collected/2026-12-14/latent_v1/train.py) |
| 在线推理与个人标定 | [predict.py](self_collected/2026-12-14/latent_v1/predict.py) · [calibrate.py](self_collected/2026-12-14/latent_v1/calibrate.py) |
| Speck 多尺度 CNN 瞳孔追踪基线 | [模型、训练与评估](self_collected/cnn_baseline/README.md) |
| EBV 预训练、迁移和样本量对照 | [ebv_matched](self_collected/2026-12-14/ebv_matched) · [transfer](self_collected/2026-12-14/transfer) |
| 事件流模拟 | [speck_lab](Eyegaze_data_generator/src/speck_lab) · [解析眼球模型](Eyegaze_data_generator/src/render/analytic_eye.py) |
| 采集接口与质量检查 | [接入示例](self_collected/2026-12-14/latent_v1/capture_ready) · [标签时序](self_collected/2026-12-14/label_timing) · [归档检查](self_collected/2026-12-16/program_audit_v33) |
| 早期实验及依赖 | [optical_lnn](optical_lnn) · [SNN 基线](snn_vgg_exp) · [历史模型模块](research) |

## 无需数据的检查

在 Python 3.11 环境中，从仓库根目录运行下列命令。测试使用构造的时间序列和临时文件，检查已知延迟的恢复、采集日志的写入与校验，以及 CNN 的预处理、训练与评估。

```shell
python -m pip install numpy scipy torch
python self_collected/2026-12-14/latent_v1/check.py Tests.test_clock_offset_fixture Tests.test_sidecar
python -m unittest discover -s self_collected/cnn_baseline -v
```

如需生成 30 Hz 屏幕刺激计划，运行以下命令。生成的 `plan_30hz.csv` 保存在脚本旁，重复运行会覆盖该计划文件。

```shell
python self_collected/2026-12-14/latent_v1/capture_ready/hook.py
```

## 复现实验的条件

- [requirements.txt](requirements.txt) 列出不同实验用到的 Python 依赖。部分历史脚本面向 Windows、CUDA 和特定目录布局，仍需按本机环境调整。
- 训练需要自行准备事件数据、标注、标定和预处理缓存。实验流程见 [reproduce.ps1](self_collected/2026-12-14/latent_v1/reproduce.ps1)。其中一些检查还依赖前序基线权重、合成数据或本地实验结果。
- `EYE_GAZE_ROOT` 可为自采对照脚本指定含历史版本目录的 EBV 工作区，`EYE_LAB` 可指定含模拟源码和本地素材的生成器目录。仓库只收录相关源码，原始录制、参与者标定、第三方素材、外部采集程序和训练权重均未分发。
- 评估时应区分人工瞳孔中心换算的方向、屏幕目标方向和独立测量的视线。动态目标下的临时标定有相应局限，估计的有效延迟还可能包含设备和显示延迟。
