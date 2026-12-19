"""Create readable results and a compact replayable archive."""
from pathlib import Path
import hashlib,json,zipfile,sys,tempfile,subprocess

root=Path(__file__).parent
d=root/'one_degree'
def load(n):return json.loads((d/f'{n}.json').read_text('utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def row(label,r):
    return f"| {label} | {r['macro']:.4f} | {r['pooled']['mean']:.4f} | "+" | ".join(f"{x['mean']:.4f}" for x in r['users'].values())+" |"


def report():
    a=load('results')
    f=a['development'];r=a['replication'];total=a['combined'];t=f['final']
    ab=load('ablations')
    table='\n'.join(row(s,f[k]) for s,k in [
        ('上轮单眼 LNN，连续输出','previous'),('上轮单眼 LNN，选最近格点','previous_nearest'),
        ('本轮双眼 LNN，连续输出，不使用网格','direction'),('连续输出直接选最近格点','simple_nearest'),
        ('利用网格自动选择校准方式，选格点','adaptive_nearest'),('再加入历史偏移修正，保留方向向量','before_snap'),
        ('**最终格点输出，开发组**','final')])
    table+='\n'+row('最终格点输出，复训组',r['final'])+'\n'+row('最终格点输出，合并组',total['final'])
    stable='\n'.join(f"| {n} | {z['direction']['macro']:.4f} | {z['before_snap']['macro']:.4f} | {z['final']['macro']:.4f} | {z['final']['pooled']['hit']:,} | {z['wrong_mean_deg']:.2f} |"
                   for n,z in [('开发',f),('复训',r),('合并',total)])
    ref=load('replay')
    assert len(ref)==48
    assert not any(x['scored_grid_disagreement'] for x in load('blind_check').values())
    mx=max(q['max_angle_deg'] for q in ref.values())
    names=['原始双眼特征','眼周位移补偿','合并原始与补偿特征','延长观察历史','增加速度和移动目标训练','较高眼位','较高眼位加训练校准扰动','较高眼位加速度和移动训练']
    exp='\n'.join(f"| {nm}（{k}） | {ab[k]['stable']['macro']:.3f} | {ab[k]['moving']['macro']:.3f} |"
                  for nm,k in zip(names,['dual','align','multi','slow','tracking','high','aug','velocity']))
    end=load('final_results')
    names=('development','replication','third','all')
    labels=['第一批 6601–6603','第二批 6701–6703','第三批 6801–6803','全部种子']
    tab2='\n'.join(row(label,end[key]['final']) for key,label in zip(names,labels))
    e=end['all'];third=end['third']
    z=e['final']
    table_final='\n'.join(row(name,e[k]) for name,k in [
        ('不用候选格点，直接输出方向','direction'),('仅选最近候选点','simple_nearest'),
        ('根据眼图与候选点的吻合度选择校准，选点','adaptive_nearest'),
        ('再修正偏移，输出方向，已用网格先验','before_snap'),('最后选最近格点','final')])
    for check in load('final_checks').values():assert check['blind_max_diff']['final']==0
    lag=load('lag_fit')
    txt=f"""# 在 EBV 上预测屏幕提示点能达到多少度

**第二版解码器在已知静态格点上为 {z['macro']:.4f}°，不用候选格点的连续方向为 {e['direction']['macro']:.4f}°。** 均值覆盖同样的 8,011 个单眼时间点，先算每人均值再对四人等权。网络使用双眼输入，每人需预先用独立片段校准。

## 最终方案与独立随机种子复核

第一版从开发组到复训组有波动。我们据此前两批的验证结果扩展了可选校准强度，允许自动减少噪声较大的校准点的影响。第二版在第三批任何模型开训前写入代码指纹，与模型种子一同保存在 lock2.json。没有为不同用户手选阈值。第三批检验换种子的稳定性，同一批四人仍是验证用户。

| 第二版格点输出 | 四人等权 | 帧等权 | 用户 2 | 用户 21 | 用户 22 | 用户 23 |
|---|---:|---:|---:|---:|---:|---:|
{tab2}

第三批独立种子的结果是 **{third['final']['macro']:.4f}°**。第一、二批参与了第二版方案选择。全部种子是按预定规则合并 36 个模型，包含参与选方案的模型。切勿把合并结果标成独立测试。同一任务的上轮单眼模型输出直接选最近格点，仍有 {e['previous_nearest']['macro']:.4f}° 的误差。

| 全部种子 | 四人等权 | 帧等权 | 用户 2 | 用户 21 | 用户 22 | 用户 23 |
|---|---:|---:|---:|---:|---:|---:|
{table_final}

这版按帧计算命中 {z['pooled']['hit']:,} 次，误选 {e['wrong_n']:,} 次，命中率 {100*z['pooled']['below_one']:.2f}%。误选时平均错 {e['wrong_mean_deg']:.3f}°，全部帧误差的第 95 百分位为 {z['pooled']['p95']:.3f}°。共同的 7,585 帧为 {e['common']['macro']:.4f}°，另 426 帧为 {e['extra']['macro']:.4f}°。按视点高度改为屏幕上三分之一重算，格点结果是 {e['high_origin']['macro']:.4f}°。

**限制来自候选集合。** 在三人 14,382 个移动提示点帧上，连续方向误差为 {e['moving']['direction']['macro']:.3f}°，强制选同一批静态格点则为 {e['moving']['final']['macro']:.3f}°。即使在计分时按真实提示坐标挑最近格点，误差下界也已是 2.253°。该下界仅由候选集合与移动轨迹的距离决定，未用于训练或推理。本实验没有实现任意位置或真实眼球方向的 0.3°。

## 为什么分两版

第一版在两类网络组合上分别比较六种校准方式，合计十二种假设。第二版在每一类补充不同正则强度的几何校正，共比较二十四种假设，自动选择权重。两版仍使用同一个允许重复的候选集合。第二版的公式在 goal_shrink.py，统计和原图复核在 goal_final.py。

以下保留第一版及其消融检查，便于核对研发过程中较低的单次结果。

**已知静态格点时，开发组为 {t['macro']:.4f}°，换全新随机种子复训为 {r['final']['macro']:.4f}°。** 开发组不用网格的连续方向误差为 {f['direction']['macro']:.4f}°。两种任务的难度和用途不同。没有证据表明真实视线或任意屏幕位置已达到 0.3°。

## 第一版计分与复训

18 人训练，4 人验证。始终对同样的 8,011 个稳定单眼时间点计分，各人双眼的评分帧合并求均值，再对 4 人等权平均。输入升级为双眼。角度单位为度。

| 推理方式 | 四人等权 | 帧等权 | 用户 2 | 用户 21 | 用户 22 | 用户 23 |
|---|---:|---:|---:|---:|---:|---:|
{table}

开发组用种子 6601–6603，复训组用 6701–6703。每组三个种子各训练四种网络，共 12 份独立权重。先用开发组三个方案的 9 份权重和四个方案的 12 份权重形成两组方向估计，再用同一套规则在不同校准结果之间自动分配权重。两组有重复成员。合并组在每种方案内先对六个种子求均值。复训集成计分前已记录解码代码指纹。复训仅改变随机种子，重复使用这四人。

| 训练批次 | 连续，无网格 | 连续，已用网格先验 | 最终选格点 | 命中帧数 | 误选时帧均误差 |
|---|---:|---:|---:|---:|---:|
{stable}

开发组命中 {t['pooled']['hit']:,} 帧，误选 {f['wrong_n']} 帧。正确选点自然得到零误差。最近的两个格点间隔为 3.46°，因此小于 1° 的格点输出全部是精确命中。按帧计，命中率 {100*t['pooled']['below_one']:.2f}%，第 95 百分位误差 {t['pooled']['p95']:.3f}°。旧版共同的 7,585 帧上格点误差为 {f['common']['macro']:.4f}°，其余 426 帧为 {f['extra']['macro']:.4f}°。

主评分沿用 1920×1080、40 英寸、400 毫米观察距离的名义几何。把从屏幕中心正前方指向预测位置和提示位置的两条射线归一化，使用叉积模长与点积的 atan2 计算夹角，再独立用半角公式验证。按实际装置近似将两条射线的眼位高度重设为屏幕上三分之一，同一批格点输出的误差为 {f['high_origin']['macro']:.4f}°。

## 哪种参考更合适

自动瞳孔参考来自眼图中的瞳孔中心及其几何映射，可以跟随眼睛的动向。估计结果可重复，并不保证绝对方向准确。此前模型对这一参考达到 0.33°。在旧版 7,585 个共同帧上，自动方向本身与提示方向平均相差 4.8573°。

静态提示点给出已知的目标坐标，适合验证能否识别用户被要求看向的位置。提示点切换、未看准、眨眼或微小眼动时，提示坐标无法告诉我们眼睛实际看向哪里。要检验生理视线准确度，需要同步且独立的眼动参考和头眼几何测量。

EBV 原论文将眼图瞳孔定位与屏幕注视精度分开评估。其图 6、图 8 和装置说明见 [Event-Based Near-Eye Gaze Tracking Beyond 10,000 Hz](https://people.eecs.berkeley.edu/~angelopoulos/publications/downloads/ebveye.pdf)。原文静态提示持续约 1.5 秒，仅最后 0.5 秒用于相关精度评估。原文图 8 中较小和较大视场平均值约为 1.6° 和 3°，并使用更多校准点和不同的删帧规则，不能直接与本次比较。

## 从零训练和漂移校正

1. 从 346×260 原图做固定暗斑定位和图块提取。以眼周梯度相对校准图的变化近似位移，无法单凭它确定是头动、相机动还是组织形变。几何和网络全部新拟合，不读取旧教师或底模输出。原图预处理复用了上轮的无标签缓存，另外独立从验证原图重建。
2. 每人的两路时间戳用相同校准点的中位时差配准。用户 21 的原始时钟差约 61.789 秒。另一眼取校正时钟上早 40–150 毫秒的可用帧，缺失则复用同眼。校准和评分角色不混用。时钟校正的精度受记录时间分辨率限制。
3. 共享图块编码器与连续时间液态循环层融合眼图。四个入选方案分别为 dual、high、tracking、aug。较高眼位在拟合时假设垂直原点为第 360 行，并采用双眼横向各 65 像素的近似偏移。aug 仅在训练用户内扰动校准点分布。tracking 以约 0.48 秒的当前及历史观测估计速度，学习预测当前提示方向。
4. 训练用户 1 和 4–20，验证用户 2、21、22、23。全部 261,663 个训练帧已处理。静态方案每轮监督 51,001 个稳定帧，速度方案额外使用 82,336 个移动帧。损失为相对当前屏幕提示方向的平滑夹角。每个模型固定轮数取最后权重，无冻结参数。未使用 3、24–27 五位保留用户。
5. 每只眼仍用原定 8–9 个校准位置，四人共 829 帧提供校准标签。扩展校准仅加入同一校准块中更早的无标签眼图作历史。全部校准块和隔离区不评分。用户 2、21、22、23 的评分帧数分别是 247、2,589、2,588、2,587。校准块散布在整段记录中，实验预先完成离线校准。
6. 连续基线输出平滑的几何方向，不需要候选点。格点方案另从训练数据提取 120 个静态位置，根据当前及过去的预测与任意候选点的接近程度选择校准方式。校准允许按离本人校准时刻的时间间隔估计漂移，不训练绝对时间到坐标的映射。用此前高置信度的格点预测递推修正局部偏移，最后取角度最近的候选点。全程允许重复位置，不输入评分窗口标记、答案、刺激顺序或下一帧。

## 反应时间与消融

只用训练集，选择前后两个稳定段各至少八帧、观测方向变化较大的 4,102 次单眼移视。把变换后的暗斑方向投影到前后稳定段中位方向的差向量上，以 40 毫秒为步长，要求连续两次达到阈值。以记录中首次改变提示坐标的帧为起点，完成位移 10%、50%、90% 的中位时间依次为 280、320、400 毫秒。99.22% 在 1 秒内首次达到 90%。这个量包含显示、采样、眼动及算法影响。达到 90% 的是相对本次观测位移，不能解释为生理反射潜伏期或到达真实目标的时刻。

用训练用户的群体中位曲线拟合延迟指数响应，约 {lag['start_ms']:.0f} 毫秒后开始变化，时间常数约 {lag['decay_ms']:.0f} 毫秒。与 {lag['diagnostic_events']} 次验证移视的中位曲线相比，均方根差为位移幅度的 {100*lag['val_median_curve_rmse']:.2f}%。这项拟合用于解释时序，未移动标签。另逐帧检查提前 280、320、400、600、800 毫秒的提示坐标，在全部 8,011 个评分时刻均与原坐标一致，统一平移标签改变不了静态主分数。正式模型中的运动补偿由速度特征与液态循环共同学习。

响应曲线和评分区间见压缩包内的 one_degree/response.png。可用 Matplotlib 执行 goal_figure.py 重绘。

下表是各方案三个开发种子等权平均，尚未做输出校准、格点推断或历史平滑。移动列来自 21–23 的 14,382 帧。所有分数均对照当时的屏幕坐标。

| 方案 | 稳定提示点 | 移动提示点 |
|---|---:|---:|
{exp}

移除第一版开发组的慢漂移时间项，格点误差由 {t['macro']:.4f}° 升至 {ab['zero_drift']['final']['macro']:.4f}°。移除扩展校准历史为 {ab['no_history_cal']['final']['macro']:.4f}°。移除五帧中位数平滑为 {ab['no_avg']['final']['macro']:.4f}°。强行在移动提示点任务上使用该组静态格点输出会得到 {f['moving']['final']['macro']:.3f}°。

## 审计与适用边界

- 从原图重建 41,969 个验证时刻，只在 829 个校准帧上提供屏幕坐标。全部 48 个网络重建了初始指纹并检查最终参数张量更新。与训练后导出的逐模型预测相比，最大角差为 {mx:.6f}°，两版各组在 8,011 帧上均没有格点判定变化。
- 解码器只读取方向预测、训练格点和个人校准等信息。把各记录截到前 38%，打乱格点列表并把时钟整体平移，前缀的格点结果保持不变。因个人校准预先完成，不能宣称完全在线免校准。
- 仅作为额外对照，若允许整轮离线分配且强制每个点只出现一次，误差可达 {ab['whole_session']['macro']:.4f}°。这个实验使用了未来信息，已从主结果排除。
- 四名验证用户用于方案比较，其评分点全部在训练用户的网格上。连续帧彼此相关，独立受试者只有四人。新的随机种子不能替代独立用户及未知位置的盲测。后续应在锁定模型后测试新的用户和格点之间的随机位置。

## 复算

解压 optical_goal.zip 后，依次运行 python -B goal_verify.py 和 python -B goal_final.py，只需 NumPy。第二版的逐帧格点结果在 final_points.npz，对照统计在 final_results.json。代码以 input_rays.npz 和 third_rays.npz 推断，独立从 score_keys.npz 读取真实坐标计分，逐项核对已有结果和文件哈希。

原图复核需要 Windows、CUDA 版 PyTorch、SciPy、NumPy 和原始数据。将 EBV_RAW 设为包含 full_images 和 full_training 的目录，在副本中依次执行 python -B goal_replay.py、python -B goal_collect.py --verify-raw 和 python -B goal_final.py --verify-raw。包内含 36 个入选模型和 12 个对照模型的权重、逐轮损失与完整代码，不含原始眼图。

完整重训可在空目录复制包内脚本，按次序运行 zero_data.py、zero_cal.py、goal_train.py、goal_motion.py、goal_align.py、goal_delay.py、goal_track.py、goal_geometry.py、goal_aug.py、goal_velocity.py、goal_repeat.py 和 goal_repeat_aug.py。再分别为最后两个脚本添加 --third 运行第三批，随后运行 goal_replay.py。复制本包 one_degree/lock2.json 和上一轮 optical_screen_zero.zip 中的 from_zero/rays.npz 到同名目录，再运行 goal_collect.py、goal_ablate.py、goal_lag.py 和 goal_final.py --pack。不同软硬件的浮点结果可能略有差异。
"""
    (root/'LNN_screen_goal.md').write_text(txt,encoding='utf-8')


def pack():
    paths=sorted(root.glob('goal_*.py'))+[root/k for k in [
        'zero_data.py','zero_cal.py','zero_train.py','zero_metrics.py','zero_residual.py','LNN_screen_goal.md']]
    paths.extend(d/k for k in ['clock.json','alignment.json','motion.json','delay.json','replay.json','lock.json',
           'third_rays.npz','lock2.json','lag_fit.json','response.png','final_results.json','final_checks.json','final_points.npz','moving_grid_floor.json',
           'input_rays.npz','score_keys.npz','results.json','prefix_check.json','blind_check.json','ablations.json'])
    for p in sorted(d.glob('*/final.pt')):paths.extend([p,p.parent/'run.json'])
    manifest={p.relative_to(root).as_posix():sha(p) for p in paths}
    for name,digest in load('lock')['files'].items():assert manifest[name]==digest
    fname=root/'optical_goal.zip'
    with zipfile.ZipFile(fname,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:z.write(p,p.relative_to(root))
        z.writestr('goal_manifest.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(fname) as z, tempfile.TemporaryDirectory() as temp:
        z.extractall(temp)
        subprocess.run([sys.executable,'-B','goal_verify.py'],cwd=temp,check=True)
        subprocess.run([sys.executable,'-B','goal_final.py'],cwd=temp,check=True)


if __name__=='__main__':
    report()
    pack()
