"""Small offline report. Expand a recording to view the model's angle traces."""
from pathlib import Path
import argparse,csv,json
import numpy as np
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=3407)
seed=ap.parse_args().seed
result=here/f'results_{seed}'
def table(name):
    with open(result/(name+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
names={'before':'EBV 直接预测','finetuned':'EBV 后训练','scratch':'同结构从头训练','previous_cnn':'之前的卷积模型','fixed':'固定平均位置'}
colors=dict(before='#7c8799',finetuned='#006f68',scratch='#c45528',previous_cnn='#6c48af',fixed='#63788a',manual='#1c2938')
d=np.genfromtxt(result/'predictions.csv',names=True,delimiter=',')
scores={(r['split'],r['model']):r for r in table('scores')}
per={(int(r['record']),r['model']):r for r in table('by_record')}
def angle(row,k='mean_deg'):return f"{float(row[k]):.2f}°"
def group(m):
    s=scores['late',m]
    return f"""<tr><th style="color:{colors[m]}">{names[m]}</th><td>{angle(scores['val',m])}</td><td><b>{angle(s)}</b></td>
<td>{angle(s,'median_deg')}</td><td>{angle(s,'p95_deg')}</td><td>{angle(s,'screen_mean_deg')}</td><td>{float(s['px']):.2f}</td></tr>"""

def trace(a):
    ts=(a['t_us']-a['t_us'][0])/1e6
    xx=66+842*ts/ts[-1]
    parts=['<svg viewBox="0 0 940 430" role="img" aria-label="按设备时间显示的水平角与俯仰角">']
    keys=['manual','finetuned','scratch']
    for i,(axis,label) in enumerate([('yaw','水平角'),('pitch','俯仰角')]):
        top=36+203*i
        parts.append(f'<text x="4" y="{top-13}" font-weight="bold">{label}</text>')
        y=np.vstack([a[k+'_'+axis] for k in keys])
        lo=np.floor(y.min()/10)*10
        hi=np.ceil(y.max()/10)*10
        if lo>=hi:hi=lo+10
        def pos(t):return top+144*(hi-t)/(hi-lo)
        for v in np.linspace(lo,hi,5):
            parts.append(f'<path d="M66 {pos(v):.1f}h842" stroke="#d9e3e8"/><text x="56" y="{pos(v)+4:.1f}" text-anchor="end">{v:g}°</text>')
        for k in np.arange(0,ts[-1],1):
            x=66+842*k/ts[-1]
            parts.append(f'<path d="M{x:.1f} {top}v144" stroke="#e2e9ef"/>')
            if i==1:parts.append(f'<text x="{x:.1f}" y="412" text-anchor="middle">{int(k)}s</text>')
        for j in [2,0,1]:
            path=''.join(('M' if k==0 or ts[k]-ts[k-1]>.045 else 'L')+f'{x:.1f},{pos(y[j,k]):.1f}' for k,x in enumerate(xx))
            parts.append(f'<path fill="none" stroke-linejoin="round" stroke="{colors[keys[j]]}" stroke-width="{[1.7,1.9,1.25][j]}" d="{path}"/>')
    return ''.join(parts)+'</svg>'
def detail(i):
    p=per[i,'finetuned'];s=per[i,'scratch'];b=per[i,'before']
    delta=float(s['mean_deg'])-float(p['mean_deg'])
    tag=' open' if i==32 else ''
    return f"""<details{tag}><summary>第 {i:03} 段　 ·　{p['n']} 点 <span>直接 {angle(b)}　 后训练 {angle(p)}　 从头 {angle(s)}　 收益 {delta:+.2f}°</span></summary>
<div class="legend"><b>━ 人工瞳孔参考</b> <b style="color:#006f68">━ EBV 后训练</b> <b style="color:#c45528">━ 从头训练</b></div>
{trace(d[d['record']==i])}</details>"""
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EBV 迁移实验 · 自采左眼</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#1c2938;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;margin:auto;max-width:1080px;padding:24px;font-variant-numeric:tabular-nums}
h1{font-size:29px;letter-spacing:-.5px;margin:0}h2{font-size:19px;margin:1.5em 0 .5em}
p{color:#425669;margin:8px 0 15px}small{color:#006f68;font-size:13px;font-weight:700;letter-spacing:1px}
.table,details{border:1px solid #dce2e6;background:white;border-radius:10px;overflow:auto}
table{border-collapse:collapse;min-width:780px;width:100%}td,th{text-align:right;padding:12px 14px}th:first-child{text-align:left}
tr+tr{border-top:1px solid #ecf0f2}tr:nth-child(3){background:#e8f6f4}tr:first-child{color:#405769;font-size:13px}
details{margin:8px 0}summary{padding:14px;cursor:pointer;font-weight:600}summary span{float:right;color:#3d5464;font-weight:400}
svg{width:100%;padding:0 14px}svg text{fill:#405769;font-size:13px}.legend{display:flex;gap:20px;justify-content:center;font-size:14px;margin-top:6px}
@media(max-width:820px){summary span{float:none;display:block;font-size:12px}.legend{font-size:11px;gap:8px}body{padding:12px}}
</style>
<small>EBV　/　F500　·　自采左眼</small><h1>预训练对瞳孔定位的影响</h1>
<p>同一人的 40 段录制。验证集为第 024–027 段，后段评估为第 032–040 段。所有方法在同一组时间点比较。误差越低越好。</p>
<div class="table"><table><tr><th>方法</th><th>验证均值</th><th>后段均值</th><th>后段中位数</th><th>后段 P95</th><th>后段目标角差</th><th>后段像素</th></tr>"""
html+=''.join(group(m) for m in names)
html+='''</table></div><p>主指标为预测方向与人工瞳孔参考方向的三维夹角。目标角差另与屏幕刺激方向比较。两个指标均使用临时标定，无法代表经独立验证的实际视线误差。</p>
<h2>各段的预测轨迹</h2><p>点开任一录制段查看水平和俯仰方向。时间从该段第一个评估点开始，间隔超过 45 毫秒处断开。收益为从头训练误差减去后训练误差，正数表示预训练有帮助。</p>'''
html+=''.join(detail(i) for i in range(32,41))
html+='<h2>验证集</h2>'+''.join(detail(i) for i in range(24,28))
html+=f'<p>种子 {seed} · 共 {len(d):,} 个评估时间点。训练使用第 001–023 段、028–031 段。各模型数据见 <a href="predictions.csv">逐点预测表</a>。</p></html>'
assert html.count('<svg ')==13 and html.count('<details')==13 and 'nan,' not in html
(result/'review.html').write_text(html,encoding='utf-8')
