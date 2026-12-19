"""Build a standalone offline chart, with expandable per-recording angular traces."""
from aggregate import read,groups,R,np
from html.parser import HTMLParser
C={'post_matched':'#03776b','post_fullrate':'#3c5dad','scratch':'#b45a23','prior_f500':'#788390','prior_cnn':'#6c617b','constant':'#566072','matched':'#03776b','fullrate':'#3c5dad'}
titles={'post_matched':'格式＋密度匹配后训练','post_fullrate':'仅格式匹配后训练','scratch':'同结构从头训练','prior_f500':'原 F500 后训练','prior_cnn':'此前自采 CNN','constant':'固定平均位置','matched':'格式＋密度匹配，直接预测','fullrate':'仅格式匹配，直接预测'}
arms=['post_matched','post_fullrate','scratch']
def legend():
    return '<div class="legend">'+''.join(f'<b style="color:{C[k]}">━ {titles[k]}</b>' for k in arms)+'</div>'
def lineplot(ax,curves,lo,hi,step,unit):
    def xx(t):return 58+864*(t-ax[0])/(ax[-1]-ax[0])
    def yy(v):return 230-206*(v-lo)/(hi-lo)
    pieces=['<svg viewBox="0 0 950 274" role="img" aria-label="三种训练方法的平均角误差变化">']
    for v in np.linspace(lo,hi,5):
        y=yy(v)
        pieces.append(f'<path d="M58 {y:.1f}H922" stroke="#e1e5eb"/><text x="48" y="{y+5:.1f}" text-anchor="end">{v:g}°</text>')
    for v in np.arange(ax[0],ax[-1]+1e-6,step):
        pieces.append(f'<text x="{xx(v):.1f}" y="254" text-anchor="middle">{v:g}{unit}</text>')
    for k in reversed(arms):
        cmd=[]
        for i,(t,v) in enumerate(zip(ax,curves[k])):
            pen='M' if (i==0 or (unit=='s' and t-ax[i-1]>.045)) else 'L'
            cmd.append(f'{pen}{xx(t):.1f},{yy(v):.1f}')
        path=''.join(cmd)
        pieces.append(f'<path d="{path}" fill="none" stroke="{C[k]}" stroke-width="{1.7 if unit=="s" else 2.6}" stroke-linejoin="round"/>')
        if unit!='s':
            for t,v in zip(ax,curves[k]):
                pieces.append(f'<circle fill="{C[k]}" cx="{xx(t):.1f}" cy="{yy(v):.1f}" r="4.2"><title>{titles[k]} · 第 {int(t)} 轮 · {v:.3f}°</title></circle>')
    return ''.join(pieces)+'</svg>'
def build():
    scores={(r['split'],r['group']):r for r in read('group_scores')}
    segments=read('group_by_record')
    d=np.genfromtxt(R/'predictions.csv',names=True,delimiter=',')
    log=read('epochs')
    epochs=np.arange(1,13)
    series={}
    for k in arms:
        values=[[float(row['val_deg']) for row in log if row['name'] in groups[k] and int(row['epoch'])==ep] for ep in epochs]
        assert all(len(x)==3 for x in values)
        series[k]=np.mean(values,1)
    html="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EBV 自采格式迁移 · 预测与误差</title>
<style>
*{box-sizing:border-box}body{background:#f6f8fa;color:#1b2d3a;font:15px/1.6 'Segoe UI','Microsoft Yahei',sans-serif;margin:auto;max-width:1060px;padding:25px;font-variant-numeric:tabular-nums}
h1{font-size:30px;margin:4px 0}h2{font-size:20px;margin:1.5em 0 .5em}small,a{color:#03776b;font-weight:600}p{color:#435867;margin:9px 0 14px}
section,details{background:white;border:1px solid #dfe6eb;border-radius:10px;overflow:auto;margin-bottom:9px}
table{width:100%;min-width:795px;border-collapse:collapse}td,th{padding:10px 14px;text-align:right}th:first-child{text-align:left}
tr+tr{border-top:1px solid #e6eaed}thead{font-size:13px;color:#495d6d;background:#eaf0f4}td:nth-child(3){font-weight:700}
summary{cursor:pointer;padding:14px;font-weight:600}summary span{float:right;display:flex;gap:36px}summary:hover{background:#f0f5f7}
svg{width:100%;min-width:540px;padding:3px 12px}text{fill:#556774;font-size:14px}details p{margin-left:20px}
.legend{display:flex;justify-content:center;gap:24px;flex-wrap:wrap;font-size:14px;padding:11px 0 0}
@media(max-width:690px){body{padding:12px}h1{font-size:22px}.legend{gap:10px;font-size:12px}summary span{float:none;gap:22px}}
</style></head><body>
<small>EBV　/　SELF-COLLECTED　 ·　左眼　 ·　纯事件输入</small>
<h1>先把 EBV 转为自采格式，再做后训练</h1>
<p>四通道卷积模型，按时间向前取 80 和 320 ms。主要对照各跑 3 个自采训练种子，显示三次评分的平均值。临时标定基于圆形运动，角误差只适合比较本次实验。数值越低越好。</p>
<section><table><thead><tr><th>训练方式</th><th>验证均值</th><th>后段均值</th><th>后段各次范围</th><th>后段 P95</th><th>目标角差</th><th>像素误差</th></tr></thead><tbody>"""
    for k in arms+['prior_cnn','prior_f500','constant','matched','fullrate']:
        late=scores['late',k];val=scores['val',k]
        def fmt(field):return f"{float(late[field]):.2f}°"
        span=fmt('min_deg')+' – '+fmt('max_deg') if k in arms else '单次'
        html+=f"""<tr><th style="color:{C[k]}">{titles[k]}</th><td>{float(val['mean_deg']):.2f}°</td><td>{fmt('mean_deg')}</td><td>{span}</td><td>{fmt('p95_deg')}</td><td>{fmt('screen_deg')}</td><td>{float(late['px']):.2f}</td></tr>"""
    html+='''</tbody></table></section><p>验证为第 024–027 段，共 4,977 点。后段为第 032–040 段，共 7,349 点。主指标采用已标定的人工瞳孔方向作参考，目标角差改用同期屏幕刺激方向。P95 取各次第 95 百分位的均值。</p>
<h2>自采训练的 12 轮验证误差</h2><section>'''+legend()
    lo=np.floor(min(min(v) for v in series.values())*2)/2
    hi=np.ceil(max(max(v) for v in series.values())*2)/2
    html+=lineplot(epochs,series,lo,hi,1,'轮')+'</section>'
    html+='<h2>后段逐条预测</h2><p>点开录制编号查看每个时间点相对人工参考的平均角误差。横轴从该段首个预测时间点开始，标注相隔超过 45 ms 时曲线断开。</p>'+legend()
    for split in ['late','val']:
        if split=='val':html+='<h2>验证段逐条预测</h2>'+legend()
        for row in segments:
            if row['split']!=split:continue
            i=int(row['record'])
            sub=d[d['record']==i]
            series={k:np.mean([sub[m+'_pupil_deg'] for m in groups[k]],0) for k in arms}
            for k in arms:assert abs(series[k].mean()-float(row[k]))<1e-6
            stats=''.join(f'<b style="color:{C[k]}">{float(row[k]):.2f}°</b>' for k in arms)
            tag=' open' if i==32 else ''
            html+=f'<details{tag}><summary>第 {i:03} 段　·　{len(sub)} 点<span>{stats}</span></summary>'+legend()
            upper=4*np.ceil(max(max(v) for v in series.values())/4)
            ts=(sub['t_us']-sub['t_us'][0])/1e6
            html+=lineplot(ts,series,0,upper,1,'s')+'</details>'
    html+='<p><a href="predictions.csv">逐点预测</a>　 ·　 <a href="summary.csv">各次结果</a>　 ·　 <a href="group_sensitivity.csv">标定敏感性</a></p></body></html>'
    HTMLParser().feed(html)
    assert html.count('<details')==13 and html.count('<svg')==14 and 'nan,' not in html
    (R/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':build()
