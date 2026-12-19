"""Create a single offline review handout. Inputs are audit outputs in this folder."""
from pathlib import Path
import base64,csv,html,re
root=Path(__file__).resolve().parent
esc=html.escape
def inline(x):
    return re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',esc(x))
body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>EyeExperiment v3.3 采集程序复核</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#24384b;background:#f1f5f7;font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-size:16px;line-height:1.84}
main{margin:0 auto;background:white;max-width:1020px;padding:4.5% 5%}header{color:#07695c;font-size:14px;letter-spacing:.08em;font-weight:600}
h1,h2{line-height:1.4;color:#143350}h1{font-size:clamp(25px,3.4vw,36px);margin:14px 0 25px}h2{border-top:1px solid #c7d9df;font-size:22px;margin-top:2em;padding-top:1.1em}
p,li{overflow-wrap:anywhere}p{margin:14px 0}li{margin-bottom:12px}strong{color:#114f62}h1+p{background:#eaf7f5;padding:1em 1.25em;border-left:4px solid #087d70}
a{color:#106065}nav{display:flex;flex-wrap:wrap;gap:8px 28px;margin:24px 0 0}figure{margin:2em 0}img{width:100%;height:auto;display:block}
.scroll{overflow:auto;margin:1.2em 0 1.5em}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.55}
th{background:#214360;color:white;font-weight:500;text-align:left;white-space:nowrap}td,th{padding:11px 13px;border-bottom:1px solid #e2e9ed}td:first-child{min-width:11em}tr:nth-child(even){background:#f6f9fb}
.data{text-align:right;white-space:nowrap}.data :is(th,td){text-align:right;padding:7px 10px;min-width:0}.data th:first-child,.data td:first-child{text-align:left;font-weight:bold}
.warn{background:#feead9;color:#9b3f10;font-weight:bold}.ok{background:#daf5ed;color:#085b50;font-weight:bold}footer{color:#667c8e;font-size:13px;margin-top:30px}
@media(max-width:700px){main{padding:6% 5%}body{font-size:15px}ul,ol{padding-left:20px}h2{font-size:20px}td:first-child{min-width:8em}table{min-width:540px}}
@media print{body{font-size:10pt;background:white}main{max-width:none;padding:0}nav{display:none}.scroll{overflow:visible}table{font-size:8.5pt}h1,h2{break-after:avoid}figure,tr{break-inside:avoid}th{color:black;border-bottom:2px solid black}.data :is(th,td){padding:5px}.data{font-size:8pt}#part7{break-before:page}}
</style><main><header>采集质量检查　 /　 2026.12.16</header>''']
lines=(root/'README.md').read_text(encoding='utf-8-sig').splitlines()
sections=0
def table(rows,cls=''):
    body.append(f'<div class="scroll"><table class="{cls}">')
    for k,row in enumerate(rows):
        tag='th' if k==0 else 'td'
        if k==0: body.append('<thead>')
        if k==1: body.append('<tbody>')
        body.append('<tr>')
        for j,x in enumerate(row):
            att=''
            if cls and k:
                if (j==2 and float(x)>0) or (j==4 and float(x)>100) or (j==5 and float(x)==0) or (j==6 and int(x)>0):att=' class="warn"'
                if j==5 and float(x)>=80:att=' class="ok"'
            body.append(f'<{tag}{att}>{inline(x)}</{tag}>')
        body.append('</tr>')
        if k==0: body.append('</thead>')
    body.append('</tbody></table></div>')
i=0
while i<len(lines):
    l=lines[i].strip(); i+=1
    if not l: continue
    if l.startswith('## '):
        if sections==0:
            body.append('''<nav><a href="#part2">手动标注</a><a href="#part3">时间同步</a><a href="#part4">头位几何</a><a href="#part5">事件通道</a><a href="#part6">下轮建议</a><a href="#part7">40 段明细</a></nav>''')
        sections+=1
        body.append(f'<h2 id="part{sections}">'+inline(l[3:])+'</h2>')
    elif l.startswith('# '): body.append('<h1>'+inline(l[2:])+'</h1>')
    elif l.startswith('!['):
        img=base64.b64encode((root/'evidence.png').read_bytes()).decode('ascii')
        body.append('<figure><img alt="'+esc(l[2:l.index(']')])+'" src="data:image/png;base64,'+img+'"></figure>')
    elif l.startswith('|'):
        rows=[l.strip('|').split('|')]
        assert lines[i].startswith('|-')
        i+=1
        while i<len(lines) and lines[i].startswith('|'):
            rows.append(lines[i].strip('|').split('|'));i+=1
        table(rows)
    elif re.match(r'^(-|\d+\.) ',l):
        typ,mark=('ul','- ') if l.startswith('- ') else ('ol',r'\d+\. ')
        body.append('<'+typ+'>')
        i-=1
        while i<len(lines) and re.match('^'+mark,lines[i]):
            body.append('<li>'+inline(re.sub('^'+mark,'',lines[i]))+'</li>');i+=1
        body.append('</'+typ+'>')
    else: body.append('<p>'+inline(l)+'</p>')
assert sections==6
body.append('''<h2 id="part7">07　逐段复核清单</h2><p>橙色提示优先复核的字段。折返不为零、最大迟到超过 100 ms、头位全程无合格帧、存在未知帧，任一条件都只用于安排复查。绿色表示头位合格占比达到暂定的 80%。方向差按有估计的帧比较固定与逐帧姿态，空缺用横线表示。高频占比只统计两处固定像素。迟到按提交前时刻相对计划计算。</p>''')
with (root/'records.csv').open(encoding='utf-8-sig') as f: recs=list(csv.DictReader(f))
rows=[['段号','有效点','折返点','高频占比 %','最大迟到 ms','头位合格 %','未知帧','方向差 P95 °']]
for row in recs:
    rows.append([row['record'].zfill(3)]+[row[k] or '—' for k in ('kept','spikes','hot2_pct','max_late_ms','pos_ok_pct','pos_unknown','pose_shift_p95_deg')])
assert len(rows)==41
table(rows,'data')
body.append('<footer>本页使用归档统计和标注曲线，不包含个人姓名、眼部原始视频或逐点模型预测。可离线阅读。</footer></main></html>')
(root/'EyeExperiment_v3.3_review.html').write_text('\n'.join(body),encoding='utf-8')
