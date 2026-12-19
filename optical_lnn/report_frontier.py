"""Generate a reproducible comparison in Chinese using audited scores."""
from pathlib import Path
import json
import csv
import statistics as st
import hashlib
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE/'frontier'


def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))
def fmt(x):return f'{x:.4f}'
def line(*s):return '| '+' | '.join(str(x) for x in s)+' |'


labels={'fits':'六组轮廓参数','rays':'加入径向亮度与半径','rays_plain':'普通 CfC，固定时间',
        'rays_relative':'用相对中心','bias':'加全局可学习偏移','full':'双轴翻转加转置',
        'horizontal':'仅水平翻转','natural':'不翻转','innovation':'输入变化门控',
        'shift':'二次轮廓拟合','shift_clean':'二次拟合，去掉质量输入',
        'shift_innovation':'二次拟合加变化门控','rim':'仅轮廓参数与边缘亮度',
        'rim_centered':'边缘亮度去方向均值','rim_dual':'边缘与即时输入旁路',
        'rim_innovation':'边缘与变化门控','join':'联合输入，自适应 CfC',
        'join_exp':'联合输入，指数状态更新','join_two':'指数更新加即时分支',
        'join_raw_two':'指数更新加即时分支，保留方向均值',
        'join_short':'联合输入，2 帧 CfC','join_long':'联合输入，8 帧 CfC',
        'join_clean':'联合输入，去掉质量输入'}


def main():
    r=read('results.json')
    s=r['scores']
    plan=r['plan']
    hist=plan['history']
    raw=read('raw_replay.json')['metrics']
    verify=read('verify_six.json')
    other=r['other']
    arms=r['arms']
    def f(name,key='all_deg'):return s[name]['fp32'][key]
    def z(name,key):return other['models'][name][key]['macro']
    delta=f('old6')-f('new6')
    out=['# 光学 LNN 在 18 人训练、4 人评估下的结果',
        '',
        f"旧六模型误差 **{f('old6'):.4f}°** 已从原眼图和权重复现。新六模型使用相同评分帧和等权规则，达到 **{f('new6'):.4f}°**，降低 **{delta:.4f}°（{100*delta/f('old6'):.1f}%）**。高运动误差从 {f('old6','high_deg'):.4f}° 降至 {f('new6','high_deg'):.4f}°。",
        '',
        f"这项进步衡量对自动瞳孔参考的复现程度。在有名义屏幕目标的 7,585 帧上，同一改动使屏幕目标误差从 {z('old6','to_screen'):.4f}° 变为 {z('new6','to_screen'):.4f}°。原始记录未提供逐帧独立实测的动态视线作为本实验的参照。",
        '',
        '## 完整数据的范围',
        '',
        '按 18 人完整训练、4 人评估的约定，本实验使用完整数据。每轮打乱全部训练帧，无抽样上限。训练用户为 1 和 4–20。四位评估用户是 2、21、22 和 23。冻结骨干与各组 LNN 都曾用这四人选轮次，方案也在这四人上筛选。项目原有的五位保留用户 3、24–27 全程未参与。',
        '',
        '| 用途 | 原记录 | 单独校准 | 隔离 | 不可读 | 实际输入 | 有自动瞳孔中心 | 原角度参考有效 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
        '| 18 人训练 | 261,663 | 0 | 0 | 0 | 261,663 | 239,932 | 237,217 |',
        '| 4 人评估 | 44,897 | 2,659 | 268 | 1 | 41,969 | 39,476 | 39,020 |',
        '',
        '训练用户自己的校准片段仍在训练记录内。全部 261,663 帧均作为窗口终点遍历，位置损失只计算有角度参考的 237,217 帧。评估组八只眼睛的校准支持帧与评估帧无重叠。评分前不按模型输出置信度筛选。不可评分的帧不计为零误差。四人其余 2,493 帧无有效自动瞳孔中心。',
        '',
        '## 为什么原来的数值这么低',
        '',
        '自动参考源于冻结教师对眼图的瞳孔分割和椭圆拟合。预测的像素中心与自动中心通过同一套逐眼校准转成视线。两者可以很接近，同时偏离屏幕目标。模型直接获得当前眼图与历史眼图，并且六个头先在像素空间等权平均。这里没有评估纯事件输入或免校准的视线预测。',
        '',
        '| 同一批 7,585 帧 | 与自动参考的角误差 | 与名义屏幕目标的角误差 |',
        '|---|---:|---:|']
    for name,label in [('backbone','冻结骨干'),('old6','旧六模型'),('new6','新六模型'),('repeat6','新六模型，重复当前帧')]:
        out.append(line(label,fmt(z(name,'to_proxy_matched')),fmt(z(name,'to_screen'))))
    out.extend([line('自动参考自身','0.0000',fmt(other['proxy_to_screen']['macro'])),'',
        '单位为度。共同子集取屏幕目标稳定且两种参考均有效的帧。用户 2、21、22、23 分别占 225、2,530、2,467、2,363 帧。名义目标描述屏幕提示，无法保证每帧实际注视到位。该指标未参与新模型训练、选轮次或确定组合权重。',
        '',
        '## 从原图和权重复算',
        '',
        '| 六模型等权平均 | 原精度实现 | 独立双精度实现 | 重新推理与存档中心最大差距（像素） |',
        '|---|---:|---:|---:|'])
    for n,label in [('old6','旧模型'),('new6','新模型')]:
        v=raw[n]
        out.append(line(label,f"{v['all_deg']:.9f}",f"{v['fp64']:.9f}",f"{v['max_center_deviation_px']:.7f}"))
    out+=['',
        '旧模型为三个真实间隔自适应 CfC 和三个固定 40 ms 普通 CfC。逐一检查最佳权重、断点、轮次记录、样本键和预测。对 41,969 帧重新计算 VisionSSM 预测中心、质量概率和原图局部裁剪，与旧缓存的最大差异均为零。训练和评估的 96×64 图像没有完全相同的像素记录。',
        '',
        '独立复核使用 NumPy 双精度重建中心均值、校准映射和单位向量。角度按两单位向量的差与和的范数，用两倍的半角计算。原精度实现使用叉积模长和点积。两个算法均先按用户求均值，再对四人等权平均。',
        '',
        '## 新 LNN 的输入与结构',
        '',
        '冻结 VisionSSM，只训练光学位置修正头。从预测中心沿 64 个方向取样原始 346×260 眼图，使用六个亮度阈值估计边界并稳健拟合椭圆。在估计中心再取样一次，同时测量边缘附近的亮度变化。边缘与半径特征各压缩为 32 个方向。它们来自像素，完全不读取教师的掩码或参考中心。',
        '',
        '模型 A 为自适应 CfC（join），对方向特征减去均值。模型 B 为指数状态更新与当前观测的门控组合（join_raw_two），保留方向均值。两者均根据输入和前一状态学习逐通道时间常数，使用因果 4 帧窗口、实测时间间隔和训练集学出的全局位置偏移。状态在用户、眼别、角色、帧号中断或异常时间间隔处重置。模型不能读取身份、校准参数、未来帧、参考位置或真实质量标签。',
        '',
        '两类各按种子 3407 的用户等权角误差选一组，再用 3408、3409 复验。六模型组合在验证新种子之前固定。主结果用单视图，像素坐标等权平均，无逐人分配或拟合组合权重。',
        '',
        '## 主指标、运动与尾部误差',
        '',
        '| 配置 | 用户等权 | 高运动 | 按帧等权 | 人均第 95 百分位 | 人均中心偏差（像素） |',
        '|---|---:|---:|---:|---:|---:|']
    for n,label in [('backbone','冻结骨干'),('old6','旧六模型'),('optical1','一次轮廓测量，无 LNN'),
                    ('optical2','二次轮廓测量，无 LNN'),('best_single','入选六个头中的最佳单模型'),
                    (hist[0],'A 三模型'),(hist[1],'B 三模型'),('new6','新六模型'),
                    ('repeat6','重复当前帧，重新训练六模型'),('new6_x4','新六模型，每头四视图'),
                    ('new6_ep10','新种子固定 10 轮，六模型'),('repeat6_ep10','新种子固定 10 轮，重复当前帧')]:
        b=s[n]['fp64']
        out.append(line(label,fmt(f(n)),fmt(f(n,'high_deg')),fmt(b['micro_deg']),fmt(b['p95']),fmt(b['pixel'])))
    out+=['',
        '角误差单位为度。高运动阈值为训练集上四分位 10.2528°/s。四视图采用不翻转、水平翻转、垂直翻转和双轴翻转，需要 24 次头部前向计算。单视图需要 6 次。质量输出始终冻结，按用户等权的有效参考输出覆盖率为 92.70%，没有据此缩小评分范围。',
        '',
        '| 用户 | 有效帧 | 旧六模型 | 新六模型 | 误差下降 | 新六模型高运动 | 误差变小的帧占比 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for i,(a,b) in enumerate(zip(s['old6']['fp32']['per_user'],s['new6']['fp32']['per_user'])):
        out.append(line(a['user'],f"{a['references']:,}",fmt(a['all_deg']),fmt(b['all_deg']),
            fmt(a['all_deg']-b['all_deg']),fmt(b['high_deg']),f"{r['improvement']['fraction_improved'][i]:.1%}"))
    out+=['',f"去掉任一人后，另外三人平均误差下降 {min(r['improvement']['leave_one_out']):.4f}° 至 {max(r['improvement']['leave_one_out']):.4f}°。用户 2 的第 95 百分位误差却由 {s['old6']['fp64']['per_user'][0]['p95']:.4f}° 升至 {s['new6']['fp64']['per_user'][0]['p95']:.4f}°，少数较大的偏差仍未解决。",
        '',
        '| 参考覆盖范围 | 帧数 | 旧六模型 | 新六模型 |',
        '|---|---:|---:|---:|',
        line('原有参考','39,020',fmt(f('old6')),fmt(f('new6'))),
        line('有自动中心但事件包尚未就绪','456',fmt(z('old6','extra_only')),fmt(z('new6','extra_only'))),
        line('全部有自动中心的帧','39,476',fmt(z('old6','extended')),fmt(z('new6','extended'))),
        line('历史光学比较子集','35,714',fmt(f('old6','legacy_deg')),fmt(f('new6','legacy_deg'))),'',
        '扩展口径使用同一校准在双精度下重新映射全部自动中心。新增帧只用于额外评分。',
        '',
        '## 历史输入与轮次选择',
        '',
        '| 配置 | 三个单模型误差 | 均值 ± 样本标准差 | 头部参数量 |',
        '|---|---|---:|---:|']
    for i,a in enumerate(hist):
        for post,lab in [('', '历史'),('_repeat','重复当前帧'),('_ep10','历史，固定 10 轮'),
                         ('_repeat_ep10','重复当前帧，固定 10 轮')]:
            vals=[rr['val']['all_deg'] for rr in arms[a+post]['rows']]
            out.append(line('AB'[i]+' '+lab,'、'.join(map(fmt,vals)),f"{st.mean(vals):.4f} ± {st.stdev(vals):.4f}",
                           f"{arms[a]['rows'][0]['parameters']:,}"))
    out+=['',
        f"主实验中，用真实历史替换重复当前帧，六模型误差变化为 {f('new6')-f('repeat6'):+.4f}°。固定 10 轮检查中变化为 {f('new6_ep10')-f('repeat6_ep10'):+.4f}°。负数表示历史有益。重复输入组保留时钟和窗口有效性，只替换图像、预测中心、质量概率及轮廓特征。",
        '',
        f"另做同权重替换。历史模型在推理时重复当前帧的误差为 {raw['new6']['same_weights_current']['all_deg']:.6f}°，仅改用固定 40 ms 的误差为 {raw['new6']['same_weights_fixed_clock']['all_deg']:.6f}°。此检查含有输入分布变化。不能将相对旧六模型的全部收益归给时序记忆。",
        '',
        '固定轮次检查另取 5501、5502、5503 三个种子，学习率恒定 0.0002，训练中不计算评估分数，也不回滚，只评分第 10 轮。它检验轮次选择的影响。结构、骨干与评估人群保持不变。',
        '',
        '## 训练与筛选记录',
        '',
        f"本轮共 {r['runs']} 次完整拟合、{r['epochs']:,} 个完整轮次。每轮 512 次更新，批量 512，末批 31 条。逐轮核验人数、帧数和训练记录。模型权重与逐帧结果均经重放检查。先前 79 次实验不计入本轮。",
        '',
        'AdamW 初始学习率 0.0002，权重衰减 0.0001，梯度范数上限 5。位置损失为 8 倍平滑射线弦长加 2 倍归一化中心 Smooth L1。主实验连续 5 轮未改善则恢复最佳网络及优化器状态并减半学习率，共减半 5 次，之后等待收敛。改善阈值为 0.0001°。以下为探索性筛选，只列首个种子。',
        '',
        '| 配置 | 改动 | 角误差 | 高运动 | 最佳轮 / 总轮数 |',
        '|---|---|---:|---:|---:|']
    for k,name in labels.items():
        rr=arms[k]['rows'][0]
        out.append(line(k,name,fmt(rr['val']['all_deg']),fmt(rr['val']['high_deg']),f"{rr['epoch']} / {rr['epochs']}"))
    lat=read('latency.json')['models']
    out+=['','## 推理成本与复验','',
        f"在 RTX 5060 Ti 上，单眼、批量 1，128 次计时的中位数由 {lat['old6']['p50_ms']:.2f} ms 增至 {lat['new6']['p50_ms']:.2f} ms。旧、新第 95 百分位分别为 {lat['old6']['p95_ms']:.2f} 和 {lat['new6']['p95_ms']:.2f} ms。此计时使用已在 GPU 上的两种分辨率眼图，覆盖前端、特征计算和六个头，复用前 3 帧的输入特征。未含相机、解码、缩放、数据传输和角度映射。设备负载会影响结果。",
        '',
        '解压后可直接运行第一条命令，只需 NumPy。它使用包内逐帧误差复算汇总，不能验证图像推理。第二条命令从两种分辨率的眼图和权重重建两套集成及时间窗口，依赖原 F500、F499 工程与 CUDA 环境，默认根目录在 optical_data.py 中配置。',
        '',
        '```powershell',
        'python -B check_scores.py',
        'python -B replay_bundle.py',
        '```','',
        '压缩包包含本轮权重与完整训练曲线、旧六模型权重、逐帧配对结果、汇总 JSON、训练和评分代码及 SHA-256 清单。未打包原始眼图、大型特征缓存或优化器续训断点。完整重训请在新目录按 REPRODUCE.md 操作。']
    comp=read('latency_compare.json')
    rows=['第二次计时对比新模型的即时执行和 CUDA 图重放。两者都使用同一段训练用户图像，每项记录 128 次。只有 LNN 头使用图重放，前端和轮廓测量仍即时执行。','','| 配置 | 中位数（ms） | 第 95 百分位（ms） |','|---|---:|---:|']
    for k,desc in [('single','最佳单头'),('new6','六头'),('single_graph','最佳单头，图重放'),('new6_graph','六头，图重放')]:
        v=comp['models'][k]
        rows.append(line(desc,f"{v['p50_ms']:.2f}",f"{v['p95_ms']:.2f}"))
    rows.extend(['',f"计时片段中，同权重两种执行方式的输出最大差距为 {comp['max_graph_deviation_px']:.7f} 像素。计时使用连续窗口和固定 40 ms 间隔，结果不足以保证双眼或完整采集流程的实时性。推荐单视图六头做精度评估。若只保留一份权重，入选组中表现最好的是 {plan['best_single']}。",''])
    i=next(i for i,l in enumerate(out) if l.startswith('解压后'))
    out[i:i]=rows
    (HERE/'LNN_18x4.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
    with (ROOT/'runs.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['arm','seed','epoch','epochs','all_deg','high_deg','legacy_deg','user2','user21','user22','user23','sha256'])
        for a,rr in arms.items():
            for v in rr['rows']:
                q=v['val']
                writer.writerow([a,v['seed'],v['epoch'],v['epochs'],q['all_deg'],q['high_deg'],q['legacy_deg'],
                                *(u['all_deg'] for u in q['per_user']),v['weights_hash']])


if __name__=='__main__':main()
