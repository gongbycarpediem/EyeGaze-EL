# Speck 事件相机瞳孔追踪基线

本目录整理自 `spatial40` 的 `fusion` 实验，兼容原权重 `fusion42.pt`。模型使用普通卷积和 SiLU 激活，从双极性事件流预测 128 × 128 传感器上的瞳孔中心坐标。训练只用人工瞳孔标注，视线角度在评估阶段计算。代码包不含受试者数据和权重。

## 先验证环境

在本目录运行下列命令。自动测试会临时生成小型模拟数据，在 CPU 上完成预处理、训练、保存、加载和评估。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

本次复核使用 Python 3.14.7、NumPy 2.5.2 和 PyTorch 2.14.0+cu132。脚本默认优先选用 CUDA，支持 BF16 时启用混合精度。可以加 `--device cpu` 使用单精度推理。完整训练会把所有时间表面缓存在所选设备上，仅输入就约占 2.65 GiB，另需中间激活和梯度空间。

## 数据目录

下文用 `data/success` 表示数据根目录，可以换成实际路径。训练沿用 40 条记录的划分，目录名从 `record_001` 到 `record_040`。

| 每条记录内的文件 | 使用内容 |
| --- | --- |
| `events.csv` | 保留原列顺序，读取第 2、4、5、6 列，即设备时间戳（微秒）、x、y、feature（极性 0 或 1） |
| `events_manual_pupil_sliding.csv` | 读取第 2、5、6 列，即 device_time_us、pupil_x_px、pupil_y_px。时间戳须严格递增 |
| `presentation.csv` | 评估用 submit_after_ns、yaw_deg、pitch_deg |
| `speck_timing.json` | 评估用 stopwatch_start_host_estimate_ns |

以上 CSV 均带一行表头，列号从 1 开始。训练需要前两项。角度评估还需要验证集和测试集的后两项。单条推理只需要事件文件和模型权重。

## 训练与评估

```bash
python train.py --data data/success --out runs/baseline
python evaluate.py --data data/success --weights runs/baseline/fusion42.pt
```

默认随机种子 42，训练 16 轮，每批 128 个样本。优化器为 AdamW，学习率 0.006，损失为 Smooth L1，β 为 3 像素。按验证集平均欧氏距离选取最佳权重。复跑请指定新输出目录，避免覆盖已有实验。

训练输出包括最佳权重 `fusion42.pt`、测试集逐点预测 `fusion42.csv` 和验证历史 `fusion42.json`。已经有测试集预测表时，可以直接重算指标。

```bash
python evaluate.py --data data/success --predictions runs/baseline/fusion42.csv
```

### 单条无标注记录推理

```bash
python predict.py --events data/success/record_008/events.csv --weights runs/baseline/fusion42.pt --out runs/trace.csv --step-us 5000
```

从第一条事件开始，每 5 ms 输出一次设备时间和瞳孔中心坐标。评估需要按人工标注的时间戳采样，请用 `evaluate.py --weights`。单条推理导出的三列轨迹不适用于 `--predictions`。

## 网络与预处理

1. 对每个像素和极性，保存截至查询时刻最近一次事件的时间。时间表面取 `exp(-Δt / 100 ms)`，从未触发的位置为 0。每条记录单独初始化。推理步长和衰减时间常数相互独立。
2. 串联五层 3 × 3 空洞卷积，每层输出 8 个通道，膨胀率依次为 1、2、4、8、16。各层使用 SiLU，保留 128 × 128 分辨率。网络不使用池化、额外 XY 输入通道或脉冲神经元。
3. 拼接五层特征得到 40 个通道，用 1 × 1 卷积生成一张得分图。对全部空间位置做 softmax 后，用概率加权坐标网格，输出连续的 (x, y)。总计 2,529 个可训练参数。

## 原实验结果

按记录划分，验证集为 007、015、023、031、039，测试集为 008、016、024、032、040，其余 30 条用于训练。对应训练、验证、测试样本数分别为 33,039、5,398 和 5,042。原实验在第 5 轮取得最低验证误差。下表用该轮保存的权重在测试集上复核，跨设备重训可能有数值差异。

| 指标 | 比较对象 | 有效点数 | 平均误差 |
| --- | --- | ---: | ---: |
| `mean_px` | 预测瞳孔中心与人工标注的像素距离 | 5,042 | 4.756 px |
| `mapped_deg` | 预测瞳孔和人工标注分别映射到视线方向后的夹角 | 5,042 | 3.165° |
| `target_deg` | 预测瞳孔映射的视线方向与屏幕刺激目标方向的夹角 | 5,031 | 7.574° |

评估先用验证集的人工瞳孔坐标和屏幕角度拟合仿射映射，测试时固定该映射。屏幕时间按 `(submit_after_ns - stopwatch_start_host_estimate_ns) / 1000` 换算为微秒，对 yaw 和 pitch 做线性插值。超出显示记录时间范围的 11 个测试点只从目标角差统计中排除。

7.574° 的参照物是屏幕刺激目标。实际眼睛可能滞后于目标，标定和时间对齐也会影响结果，因此该数值不能直接解释为对真实注视方向的测量精度。
