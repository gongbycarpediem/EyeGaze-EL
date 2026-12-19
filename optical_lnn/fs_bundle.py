"""Export reproducible scores, disjoint training logs and all new parameters."""
from fs_source import *
import zipfile

def report():
    audit=json.loads((RUN/'verified.json').read_text())
    names=['LNN','SNN','CalSNN','Fusion','ZeroEvents','Gated','ZeroGated','Temporal','Final','old_end_to_end','old_past','old_recording']
    rows=[]
    for k in names:
        r=audit['results'][k]
        rows.append(f"| {k} | {r['full']['macro']:.6f} | {r['stable']['macro']:.6f} |")
    table='\n'.join(rows)
    lines=[]
    s=json.loads((RUN/'population.json').read_text())
    for k in ('train','validation'):
        for u,r in s[k]['counts'].items():
            lines.append(f"| {k} | {u} | {r['n']} | {r['label']} | {r['stable']} |")
    people='\n'.join(lines)
    review=f"""# 原始屏幕标注复验

## 分组与训练

18 人训练，另外 4 人验证。每次训练的每一轮都将全部 244,972 个带屏幕标注的训练时刻打乱且恰好遍历一次，包括 162,636 个静态提示帧和 82,336 个移动提示帧。没有采用眨眼、注视质量、置信度过滤，也没有用瞳孔或网格替换标签。每轮 479 个批次。每个网络独立从随机参数开始，9501、9502 两个种子，32 轮。两套光学与事件编码器、两类融合网络和一个时序回归模块，共 10 次训练。

验证端原始眼图和事件取自 4 名验证用户。两眼共 41,969 个验证帧，每帧均保存输出。40,023 帧有原始提示点，含 25,641 个静态提示帧和 14,382 个移动提示帧。其余 1,946 帧为开始或暂停，原文件记为 (0,0)，无提示点。原有静态稳定口径保持 8,011 帧。4 人另有独立的 829 个带标签的离线个人校准帧，未进入这两列计分或网络训练。4 人的验证结果用于比较预测方案。

| 分组 | 用户 | 可读时刻 | 带屏幕标注 | 静态稳定 |
|---|---:|---:|---:|---:|
{people}

## 同一屏幕坐标算法

验证预测文件只有用户、眼别、帧号、原时间戳、最终预测坐标。计分入口单独从 PNG 文件名读取原始屏幕行与列，转为 (列,行)，逐帧核对索引。用固定 1920×1080、对角线 1016 mm、中心正前方 400 mm 的几何，将两个坐标转成方向。夹角取方向叉积的长度和点积的 atan2，转为度。每人先取帧均值，再对四人等权。完整计分与静态稳定计分分列。评分器没有候选点表，没有可替换的参考入口。

| 预测 | 全部 40,023 帧，度 | 原静态稳定 8,011 帧，度 |
|---|---:|---:|
{table}

LNN 使用眼图。SNN 只使用事件信号和双眼同步，CalSNN 另用个人独立校准片段做连续坐标校正。Fusion 直接融合双眼和 SNN 输出，Gated 根据事件强度和运动变化调节修正幅度。ZeroEvents 和 ZeroGated 将同一权重模型的事件数据全部置零。Temporal 在本轮 18 人训练集上学习如何综合两路预测及最近 200 毫秒的变化。Final 等权平均 LNN 和 Temporal 的连续像素预测。新方案不吸附候选位置，不作整段分配，不用后续验证帧。旧三行依次为之前的端到端、历史候选和整段候选预测，仅用于原始坐标复核。

## 事件数据与误差来源

事件原始文件为 44 份 events.aerdat，逐条解析极性、纵横位置和时间戳。每条记录 9 字节，累计 674,963,569 条完整记录，另有 114 个不完整结尾字节。18 人训练记录归入可读训练帧 568,911,517 条，4 人验证记录归入可读验证帧 97,805,450 条。另归入个人校准片段 7,997,899 条、隔离区 239,940 条，8,763 条晚于末帧。统计为原始事件归箱数，各训练输入按自己的历史窗口汇总。

SNN 将当前和此前最多约 1.08 秒的正负极性分开，统计 5 个时间段内 16×12 个传感器区域的事件数量，再输入泄漏积分发放神经元。这个网络在本轮重训。所有预测网络的损失目标均为原始屏幕标注。

全量最优的 Final 为 6.8796°。静态提示切换后前 300 毫秒的 5,354 帧贡献 5.0940°，占 74.0%。该贡献值的分母仍是每人的全部带标注帧数，四类加和等于完整误差。提示切换时刻仅用于事后分析。上轮呈报的 0.01555° 和 0° 都来自静态稳定帧，两套方法在全标注范围的同口径结果分别为 11.6529°、11.6224°。

## 复查

- `screen_18x4_frames.csv` 逐帧列出原图文件名、原始坐标、各模型浮点预测和角误差。`in_original_8011` 明示原定静态稳定帧。
- `screen_full` 包含全部 41,969 帧输出、模型参数、逐轮打乱顺序的摘要与逐人训练数。每次训练均核对初始化和最终权重。两套训练输入特征从原始图像缓存重建后最大差均为零。
- 设置 `EBV_RAW` 为包含 full_training 和 full_images 的数据目录。如果事件数据和 PNG 图像搬迁，用 `EBV_NATIVE` 指向含 user1 等目录的原生数据根目录。原图、事件和训练特征缓存未随包分发。
- 运行 `python fs_score.py screen_full/Final.npz` 从原文件名评分，只需 Python 3.11 或更高版本及 NumPy。运行 `python fs_audit.py` 重放全部训练顺序并核对所有分数，需要 PyTorch。评分拒绝外加参考、少帧、错误用户、时刻错位、帧顺序改变或非有限坐标。训练检查拒绝验证用户参与训练。
- GPU 回放依次运行 `python fs_infer.py`、`python fs_temporal.py`、`python fs_blend.py`。验证查询的屏幕坐标、刺激类型和计分窗口均从输入副本移除。需要 CUDA 版 PyTorch 和 SciPy。
- 重训请用新目录，复制源码、screen_full/population.json，保留原样本摘要。依次运行 `fs_rebuild.py --build`、`fs_events.py`、`fs_fit.py LNN 9501 9502`、`fs_fit.py SNN 9501 9502`、`fs_fit.py Fusion 9501 9502`、`fs_gate.py`、`fs_infer.py --write`、`fs_material.py`、`fs_temporal.py --train --write`、`fs_blend.py` 和 `fs_audit.py --write`。各命令前加 python。本轮重建特征用校验模式与已有训练缓存逐项对照。
"""
    (HERE/'screen_18x4.md').write_text(review,encoding='utf-8')

def main():
    report()
    files={}
    with zipfile.ZipFile(HERE/'LNN_continuous.zip') as z:
        for name in ('cc_spectrum cc_fuse cc_relative cc_motion cc_wide cc_ellipse cc_anchor cc_affine cc_train cc_metric '
                    'goal_geometry goal_align goal_train zero_train zero_data zero_cal zero_metrics zero_residual goal_drift '
                    'goal_predict goal_track goal_replay goal_motion cc_optical').split():
            key=name+'.py'
            files[key]=z.read(key)
    for p in [*HERE.glob('fs_*.py'),HERE/'screen_18x4_frames.csv',*RUN.glob('*.npz'),*RUN.glob('*.json')]:
        if p.name!='fs_bundle.py':files[p.relative_to(HERE).as_posix()]=p.read_bytes()
    for p in RUN.glob('*/done.json'):
        for q in p.parent.iterdir():files[q.relative_to(HERE).as_posix()]=q.read_bytes()
    files['README.md']=(HERE/'screen_18x4.md').read_bytes()
    files['protocol.md']=(HERE/'AGENTS.md').read_bytes()
    sums={k:hashlib.sha256(v).hexdigest()for k,v in files.items()}
    files['manifest.json']=json.dumps(sums,indent=2).encode()
    path=HERE/'screen_18x4.zip'
    with zipfile.ZipFile(path,'x',compression=8) as z:
        for k,v in sorted(files.items()):z.writestr(k,v)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in sums.items())
    print(path.stat().st_size,len(files))

if __name__=='__main__':main()
