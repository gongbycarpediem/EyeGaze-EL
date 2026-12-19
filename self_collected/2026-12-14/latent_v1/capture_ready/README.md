# 给采集端的接入说明

现有主程序尚未接入。这个目录的 Python 文件只依赖标准库。它们在每个新录制目录内创建 gaze_sidecar_v1，拒绝覆盖同名目录。保留原始 events.csv 和旧输出。每个受试者使用稳定的匿名编号，每次摘戴设备、调整镜头方向、改变焦距或滑动相机都更换 mount_id。保存左右眼和佩戴编号的对应关系。请给采集程序的开发者同时提供 [接口](hook.py)、[配置样例](metadata.example.json) 和 [检查程序](validate.py)。

## 需要接入的回调

1. **启动。** 从实际设备填写配置，距离单位为毫米，屏幕按实际可见区域记录。用当前宽高和屏幕中心为原点的物理坐标渲染目标。右为正 x，上为正 y。旧版 eye_origin_mm 采用左眼在摄像头坐标中的位置，x 向摄像头图像右，y 向下，z 指向被试。保留原始坐标定义和换算版本。示例中的屏幕尺寸仅适用于本次设备，空值代表尚未提供。记录事件相机焦距、主点、畸变、镜头姿态、眼到事件相机位置关系、极性映射、裁切旋转、阈值、滤波、不应期和固件版本。
2. **呈现。** 点位指令、提交时间和能够独立测量的屏幕实际发光时间分列保存。frame_id 全局唯一，stimulus_id 允许重复。未测实际呈现时传 None。计划显示时间不能填入实际时间。每帧同时保存目标类型和是否可见。记录帧号跳过、暂停与掉帧，不能按固定帧率反推时间。
3. **同步。** 记录实际采集到的共同脉冲。host_ns 采用同一单调时钟，device_us 为原始设备计数。用开始、中途和结束的多个对应点估计偏移与漂移。光电二极管或硬件同步脉冲的来源分别写 photodiode 或 hardware_pulse。仅有软件轮询时，source 需明确为软件估计。采集期间保存头位，记录相机移动与重新佩戴。
4. **标注。** 记录原始鼠标点击对应的真实播放帧、设备时刻和事件窗口。observation_id 可用标注视频的原始帧号和标注员编号组合生成。frame_id 用于关联屏幕刺激，未知可留空。保留点击动作和编辑历史。raw_x、raw_y 与 corrected_x、corrected_y 分列，坐标以原始 128×128 传感器左上为原点，x 向右，y 向下。method 可选 manual、held、linear、smooth、independent 或 invalid。眨眼、遮挡和主观无法判断记录有效性，blink 留空表示未知。跳帧时保留空白，不把空白写成零坐标。记录原始事件及有条件时的同步灰度眼图，回放时按真实时间戳定位。
5. **独立参考。** reference 流只写独立参考设备或经人工复核的独立视线测量及其来源。禁止用屏幕目标替代。屏幕目标是引导信号。左右转头、有意不跟随、自然眨眼可单独标记任务区间，避免把整段指令直接当成逐帧事实。
6. **结束。** 在 I/O 线程顺序落盘，主线程只取时间戳并入队。关闭时排空队列。执行 `python validate.py 路径/gaze_sidecar_v1`，检查脉冲残差、时间戳、越界、缺失帧和真值来源。2 ms 为检查提示阈值，不是硬件精度承诺。通过格式检查也不等于物理同步已验证。

## 最小调用

```python
from hook import Recorder
with Recorder(trial_dir, metadata) as rec:
    # Display function callback, called once per displayed frame
    rec.log("presentation", sequence=seq, frame_id=frame_id,
            stimulus_id=target_id, kind=kind, planned_ns=planned_ns,
            submit_ns=submit_ns, present_ns=measured_ns_or_none,
            x_mm=x_mm, y_mm=y_mm, visible=1)
    # Each physically matched pulse
    rec.log("sync", pulse_id=pulse_id, device_us=device_us,
            host_ns=host_ns, source=source)
```

现有事件存储线程保持不变。所有可用字段列在 hook.FIELDS 中。独立标注进程应另存标注日志，完成后按 observation_id 合并并生成新的版本，保留原文件和无效点。不要向已关闭的 Recorder 写入。

## 可直接载入的刺激计划

运行 `python hook.py` 可用固定种子 42 生成 `plan_30hz.csv`，共 3,126 个计划帧，约 104.2 秒。屏幕物理坐标需按当前窗口和视口映射。首段随机九点静态标定，每点 1.8 秒，独立五点检查。随后顺逆方向各三种速度，每圈 68、102 或 136 帧，每种重复三圈，再做跳点和末尾检查。保存各个目标实际稳定注视区间，可在不同块间增加休息并重新测同步。使用不重叠的拟合点和检查时段。独立检查不得用于拟合个人偏移。建议同一被试重戴后重复，另留一次新佩戴和从未训练过的受试者。

## 拿到源码后优先查找

- 设备启动、计数器重置、时间单位、传感器内参和事件所有字段的转换。
- 视频解码与播放循环、显示提交回调、硬件同步或光电触发入口。
- 事件回放帧生成、鼠标回调和滑窗标注的原始帧绑定、插值和平滑导出。
- 对每个记录的配置快照、被试匿名编号、佩戴编号及标定有效期。
