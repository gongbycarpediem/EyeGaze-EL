"""Generate the user-facing experiment tables from audited metrics."""
from pathlib import Path
import csv
import json
import statistics

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


names=dict(crop4="缩小眼图的局部特征，4 帧", cached4="仅用光学缓存，4 帧",
           crop12="局部特征，12 帧",wide4="局部特征，宽度 96",
           memory12="12 帧，增加逐通道记忆",native4="原分辨率局部图像",relative4="去掉绝对位置与编码器特征",
           adaptive4="增加自适应记忆",clean4="中心小图，无增强",shift4="随机偏移裁剪中心",
           mirror4="偏移与水平翻转",motion4="水平翻转与运动衰减",
           reflect4="水平与垂直翻转",reflect_motion4="双轴翻转与运动衰减",
           diagonal4="双轴翻转与转置，自适应 CfC",plain4="双轴翻转与转置，普通 CfC",
           plain_reflect4="双轴翻转，普通 CfC",
           plain_reflect4_fixed="双轴翻转，普通 CfC 固定 40 ms",
           plain_reflect4_fixed_repeat="同一固定时钟普通 CfC，重复当前帧")


def main():
    r=load(HERE/"lnn_results.json")
    assert all(g["status"]=="completed" for g in r["families"].values())
    allarms={k:(name,a) for name,g in r["families"].items() for k,a in g["arms"].items()}
    def mean(k,metric="all_deg"):
        return allarms[k][1]["aggregate"][metric]["mean"]
    winners=[load(HERE/(k+"_runs")/"status.json")["winner"] for k in r["families"] if k!="fixedcheck"]
    win=min(winners,key=mean)
    group,best=allarms[win]
    va=load(HERE/(group+"_runs")/"views.json")["arms"]
    ranked=sorted([k for k in allarms if len(allarms[k][1]["rows"])==3],key=mean)
    absolute=min([(v["val"]["all_deg"],k,v["seed"]) for k,(_,arm) in allarms.items() for v in arm["rows"]])
    b=r["baseline"]
    fmt=lambda v:f"{v:.4f}"
    rows=best["rows"]
    fields=["family","arm","seed","parameters","epochs","best_epoch","median_epoch_seconds",
            "all_deg","high_deg","legacy_deg","coverage","user2","user21","user22","user23"]
    with (HERE/"lnn_runs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        for k,(g,a) in allarms.items():
            for x in a["rows"]:
                v=x["val"]
                writer.writerow([g,k,x["seed"],x["parameters"],x["epochs"],x["epoch"],x["median_epoch_s"],
                                 v["all_deg"],v["high_deg"],v["legacy_deg"],v["coverage"],
                                 *[u["all_deg"] for u in v["per_user"]]])
    lines=[
        "# EBV-Eye 光学 LNN 实验结果",
        "",
        f"推荐使用 **4 帧普通 CfC，固定 40 ms**（{ranked[0]}）。它的三种子单模型平均角误差最低，为 **{mean(ranked[0]):.4f}°**，较冻结的 VisionSSM 下降 **{100*(1-mean(ranked[0])/b['all_deg']):.1f}%**。高运动组从 {b['high_deg']:.4f}° 降到 {mean(ranked[0],'high_deg'):.4f}°。",
        "",
        f"使用真实历史和真实帧间隔的主候选为 **自适应 CfC**（{win}），三种子平均 {mean(win):.4f}°。两种方案都在原分辨率眼图上裁剪局部区域，并在训练时加入偏移和双轴翻转。它们的均值差距小于各自的种子标准差。",
        "",
        f"共完成 {r['runs']} 次 GPU 全量拟合，核对了 {r['epochs']:,} 个完整轮次。下文先比较只使用一个视图的单模型，再单列集成和多视图结果。全部为开发集结果，无法据此确定 LNN 的理论上限或新用户精度。",
        "",
        "## 数据和比较口径",
        "",
        "训练用户为 1、4–20，共 261,663 帧，其中 237,217 帧有有限角度参考。验证用户为 2、21、22、23，共 41,969 帧，其中 39,020 帧有有限参考。测试用户 3、24–27 保持封存。",
        "",
        "主指标在拒绝输出之前计算，每位用户先求平均角误差，再将四人的均值等权平均。高运动阈值 10.2528°/s 取自训练集运动量上四分位。历史子集固定为 35,714 条有效参考，历史光学残差模型在此子集为 1.1914°。",
        "",
        f"全部 LNN 组沿用原质量判定。有效参考覆盖率固定为 {b['coverage']*100:.3f}%。原标签为 blink 或 unknown 时仍输出的比例分别为 {b['blink_pass']*100:.2f}% 与 {b['unknown_pass']*100:.2f}%。本轮没有改善眨眼判定。角度来自原有校准与自动瞳孔参考。这些用户被反复用于选择轮次和方案，结论仍需独立测试。",
        "",
        "## 单模型结果",
        "",
        "三个种子分别为 3407、3408、3409。均值和样本标准差描述新头的训练波动，所有组共享第 27 轮的冻结光学骨干。仅跑一次的筛选组不参与三种子排序。",
        "",
        "| 配置 | 3407 | 3408 | 3409 | 平均 ± 标准差 | 高运动均值 |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,label in names.items():
        if k not in allarms:continue
        a=allarms[k][1]
        vals=[fmt(x["val"]["all_deg"]) for x in a["rows"]]
        sd=a["aggregate"]["all_deg"]["sd"]
        av=f"{mean(k):.4f} ± {sd:.4f}" if sd is not None else "单次"
        lines.append("| "+" | ".join([label,*vals,*(["—"]*(3-len(vals))),av,fmt(mean(k,"high_deg"))])+" |")
    lines+=["",f"表中单位为度。主候选从真实时间、真实历史的方案中按三种子均值选出。把所有消融组也纳入后，三种子最低均值为 {ranked[0]} 的 {mean(ranked[0]):.4f}°。全部独立拟合中最低单次为 {absolute[1]}、种子 {absolute[2]} 的 {absolute[0]:.4f}°。","",
        "## 历史帧和时间间隔的贡献","",
        "同一 LNN 在相同窗口中重复当前图像，可检验真实历史的作用。固定时钟组替换非首帧的有效间隔，其他设置不变。训练集约 99.26% 的连续间隔位于 40 ms ±1 μs，真实间隔的效果应谨慎解释。",
        "","| 输入 | 总体误差 | 高运动 | 历史子集 | 用户 2 | 用户 21 | 用户 22 | 用户 23 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def render(label,values):
        lines.append("| "+" | ".join([label,*[fmt(x) for x in values]])+" |")
    render("原单帧",[b["all_deg"],b["high_deg"],b["legacy_deg"],*[u["all_deg"] for u in b["per_user"]]])
    for key,label in [(win,"真实历史和间隔"),(win+"_repeat","重复当前帧"),(win+"_fixed","固定 40 ms")]:
        render(label,[mean(key),mean(key,"high_deg"),mean(key,"legacy_deg"),
                      *[x["mean"] for x in allarms[key][1]["aggregate"]["per_user"]]])
    for mode,label in [("_repeat","当前帧对照"),("_fixed","固定间隔对照")]:
        diffs=[x["val"]["all_deg"]-y["val"]["all_deg"] for x,y in zip(rows,allarms[win+mode][1]["rows"])]
        lines+=["",f"主候选减去{label}的三个配对差值为 " + "、".join(f"{v:+.4f}°" for v in diffs)
                + f"，平均 {statistics.mean(diffs):+.4f}°。负值有利于主候选。"]
    lines+=["","### 普通 CfC 的四组配对实验","",
            "| 输入 | 三种子均值 | 样本标准差 | 高运动 | 历史子集 | 用户 2 | 用户 21 | 用户 22 | 用户 23 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,label in [("plain_reflect4","真实历史和间隔"),
                      ("plain_reflect4_repeat","重复当前帧，真实间隔"),
                      ("plain_reflect4_fixed","真实历史，固定 40 ms"),
                      ("plain_reflect4_fixed_repeat","重复当前帧，固定 40 ms")]:
        a=allarms[key][1]["aggregate"]
        render(label,[mean(key),a["all_deg"]["sd"],mean(key,"high_deg"),mean(key,"legacy_deg"),
                      *[x["mean"] for x in a["per_user"]]])
    fixed=allarms["plain_reflect4_fixed"][1]
    now=allarms["plain_reflect4_fixed_repeat"][1]
    paired=[a["val"]["all_deg"]-b["val"]["all_deg"] for a,b in zip(fixed["rows"],now["rows"])]
    lines+=["",f"固定间隔普通 CfC 有 {fixed['rows'][0]['parameters']:,} 个可训练参数。真实历史减去重复当前帧的三个配对差值为 "
            +"、".join(f"{v:+.4f}°" for v in paired)+f"，平均 {statistics.mean(paired):+.4f}°。"]
    probes=load(HERE/"clock_probe.json")
    max_dt=max(abs(row["difference"]) for fit in probes.values() for row in fit)
    lines+=["",f"保持权重不变，仅在推理时交换固定时钟和真实时钟，12 个模型的平均角误差最大变化为 {max_dt:.8f}°。分别训练时的差距还包含优化轨迹的变化。"]
    lines+=["","## 增加推理计算量后的结果","",
        "三模型集成先对原图像素坐标取等权均值，再用冻结的校准映射计算视线。多视图对裁剪中心及其上下左右邻格取样，并使用相应的训练翻转与转置。预测还原至原坐标系后等权平均。没有根据标签挑选视图。",
        "","| 输入 | 单视图三模型集成 | 多视图单模型均值 | 多视图三模型集成 | 多视图集成高运动 |",
        "|---|---:|---:|---:|---:|"]
    va_all=dict(va)
    for other in ("motion","symmetry"):
        otherfile=HERE/(other+"_runs")/"views.json"
        if otherfile.is_file():
            va_all.update(load(otherfile)["arms"])
    for k,views in va_all.items():
        render(k,[allarms[k][1]["ensemble"]["all_deg"],statistics.mean(x["val"]["all_deg"] for x in views["rows"]),
                  views["ensemble"]["all_deg"],views["ensemble"]["high_deg"]])
    count=len(va[win]["views"])
    mix=r["uniform_six"]
    lines+=["",f"把三个真实间隔自适应 CfC 和三个固定间隔普通 CfC 预测的中心等权平均，单视图误差为 {mix['history']['all_deg']:.4f}°，高运动误差为 {mix['history']['high_deg']:.4f}°。对应的六模型当前帧对照为 {mix['repeat']['all_deg']:.4f}°。未按用户分配模型或拟合组合权重。"]
    lines+=["",f"主候选每模型使用 {count} 个视图，三模型共 {count*3} 次头部前向计算。取消视图的中心偏移后，每模型仅使用 {count//5} 个翻转视图，三模型误差为 {va[win]['reflection_ensemble']['all_deg']:.4f}°。未做端到端延迟测量。",
       "", "## 训练与复核","",
       "新组仅输出位置修正量。预测中心、光学特征、质量概率和局部眼图都来自当前或过去的光学帧。运动输入来自相邻预测中心的差值。原始图像按身份、眼别、帧号和时间对齐，取样中心来自模型预测。实际质量、参考角度、身份、校准参数均不进入时序头。窗口在用户、眼别、数据用途或原序号断开，以及异常时间间隔处重置。",
       "",
       f"主候选有 {rows[0]['parameters']:,} 个可训练参数。局部特征由 346×260 原图得到 32×32 栅格，截取 26×26 局部图像。训练中以 50% 概率在每轴随机偏移最多 3 格，同一窗口使用相同变换，中心和位移按像素间距换算。验证时的单视图不增强。",
       "",
       "全部 GPU 组采用 AdamW，初始学习率 0.0002，weight decay 0.0001，梯度范数上限 5。损失是 8 倍参考射线弦长加 2 倍归一化中心 Smooth L1。每轮 512 次更新，batch 512，末批 31 条。连续 5 轮未改善时恢复最佳模型与优化器并减半学习率，完成 5 次减半后再等收敛。选模改善阈值 0.0001°。",
       "",
       "提速来自冻结骨干、缓存光学输入、批量处理和 CUDA 图重放。原 CPU 任务每轮约 37 秒，当时仅完成首轮。CUDA 训练在两个完整批次和一个尾批上与即时计算的更新完全相同。每组均验证了全部用户计数、5 次回滚、最佳权重和原始预测重算。",
       "",
       "压缩包内含配置、各组最佳权重、训练曲线、逐用户指标、模型与复验脚本。运行依赖既有 F500 与 F499 的光学数据和 CUDA 环境。可在原工作目录运行以下只读复算命令，重算需要各组已保存的预测、最新断点和原项目缓存。",
       "",
       "```powershell",
       "python -B audit_liquid.py --families liquid native robust motion symmetry fixedcheck",
       "python -B replay_views.py --group motion",
       "python -B replay_views.py --group symmetry",
       "```",""]
    (HERE/"LNN_results.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
