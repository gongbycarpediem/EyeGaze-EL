"""Standalone local traces, with the exported samples only. No server or web dependencies."""
from pathlib import Path
import csv,json
import numpy as np
P=Path(__file__).resolve().parent
def read(f):
    with (P/f).open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def main():
    with (P/'predictions.csv').open() as f:
        cols=f.readline().strip().split(',')
        arr=np.loadtxt(f,delimiter=',')
    records={}
    for rec in range(32,41):
        data=arr[arr[:,0]==rec]
        def take(key):return data[:,cols.index(key)]
        row=dict(t=take('t_us').astype(int).tolist(),x=np.round(take('manual_x'),2).tolist(),y=np.round(take('manual_y'),2).tolist())
        assert np.all(np.diff(row['t'])>0)
        for n,size in enumerate(['half','two_thirds','three_quarters']):
            for seed in [42,43,44]:
                for m,arm in enumerate(['scratch','post']):
                    prefix=f'{size}_{arm}_{seed}_'
                    row[str(n)+str(seed)+str(m)]=[np.round(take(prefix+k),4).tolist() for k in ('x','y','deg')]
        records[str(rec)]=row
    assert sum(len(z['t']) for z in records.values())==7349
    html="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>后段瞳孔预测对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#182e42;font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;margin:1.7em auto;padding:0 2.6%}h1{letter-spacing:.02em;margin:.2em 0;font-size:clamp(22px,3vw,31px)}p{margin:0 0 .8em;color:#4b6477}
section{background:white;border:1px solid #d8e1e8;border-radius:12px;padding:1em 1.4em;margin:1.1em 0}
#head,.row{display:flex;align-items:center;justify-content:space-between;gap:.9em;flex-wrap:wrap}select{margin-left:.45em;padding:.45em .75em;border-radius:7px;border:1px solid #b4c6d4;background:white;color:#142e44;font:inherit}
#head{justify-content:flex-start;border-bottom:1px solid #dce5eb;padding-bottom:1em}.row{margin:.9em 0}.key span{display:inline-block;font-weight:650;margin-right:1em}.man{color:#323f50}.sc{color:#1569b0}.po{color:#00816f}
canvas{width:100%;height:420px;display:block;touch-action:pan-y}input{width:100%;accent-color:#0d766a;cursor:pointer}
table{width:100%;text-align:right;border-collapse:collapse}th,td{padding:.4em .8em;border-bottom:1px solid #e6edf2}th:first-child,td:first-child{text-align:left}th{font-weight:550;color:#3d5468}tbody tr:last-child td{border:0}
small{font-size:13px;color:#516c7e}.scroll{overflow-x:auto}
@media(max-width:660px){section{padding:1em}canvas{height:378px}body{font-size:13px}th,td{padding:.45em .4em}#head{gap:.6em}}
</style></head><body><main><h1>后段瞳孔预测对照</h1>
<p>自采左眼 · 第 032–040 段 · 7,349 个时间点 · 只读本地数据</p>
<section><div id="head">
<label>录制段<select id="rec"></select></label>
<label>训练占比<select id="size"><option value="0">1/2</option><option value="1" selected>2/3</option><option value="2">3/4</option></select></label>
<label>种子<select id="seed"><option>42</option><option>43</option><option>44</option></select></label></div>
<div class="row"><div class="key"><span class="man">人工中心</span><span class="sc">从头训练</span><span class="po">EBV 后训练</span></div><div id="mean"></div></div>
<canvas aria-label="横坐标、纵坐标及相对人工中心的角误差时间序列" id="plot"></canvas>
<input type="range" min="0" step="1" value="0" aria-label="选择时间点" id="where">
<div class="row"><b id="time"></b><small>移动鼠标或拖动滑块查看逐点预测。选中滑块后可按左右键逐点移动。</small></div>
<div class="scroll"><table><thead><tr><th>来源</th><th>横坐标 / px</th><th>纵坐标 / px</th><th>角误差 / °</th></tr></thead><tbody id="instant"></tbody></table></div>
</section>
<section><b>当前录制段的平均角误差（°）</b>
<p>每行对应一档训练占比。选择不同录制段后表格同步更新。最后两列按三个种子等权平均。</p>
<div class="scroll"><table><thead><tr><th>比例</th><th>从头训练</th><th>EBV 后训练</th><th>从头三次平均</th><th>后训练三次平均</th></tr></thead><tbody id="totals"></tbody></table></div></section>
<p>时间轴按设备时间戳绘制，零点为本段首个有效预测点，断开超过 30 毫秒的间隔。坐标单位为原始传感器像素。预测中心和人工中心使用同一临时球面标定，度数用于比较瞳孔定位。独立视线精度仍需补测。</p>
</main><script>
const D=__DATA__, $=id=>document.getElementById(id), rec=$('rec'),size=$('size'),seed=$('seed'),slide=$('where'),plot=$('plot'),ctx=plot.getContext('2d');
const colors=['#344256','#1569b0','#00816f'],avg=a=>a.reduce((s,n)=>s+n,0)/a.length, f=a=>a.toFixed(2);
Object.keys(D).forEach(k=>rec.add(new Option(k.padStart(3,'0'),k)));
let d,A,B,idx=0,w,h,left=51,right=16,xpos,t0,span;
function change(){
 d=D[rec.value];A=d[size.value+seed.value+'0'];B=d[size.value+seed.value+'1'];idx=0;slide.max=d.t.length-1;
 t0=d.t[0];span=d.t[d.t.length-1]-t0;
 $('mean').textContent='本段均值　从头 '+f(avg(A[2]))+'°　后训练 '+f(avg(B[2]))+'°';
 $('totals').innerHTML=['1/2','2/3','3/4'].map((s,n)=>{
 const score=(m,k)=>avg(d[String(n)+k+m][2]);
 const values=[score(0,seed.value),score(1,seed.value),...[0,1].map(m=>avg(['42','43','44'].map(k=>score(m,k))))];
 return '<tr><td>'+s+'</td>'+values.map(v=>'<td>'+f(v)+'</td>').join('')+'</tr>'}).join('');
 draw();
}
function draw(){
 w=plot.clientWidth;h=plot.clientHeight;const scale=Math.min(2,window.devicePixelRatio||1);
 plot.width=w*scale;plot.height=h*scale;ctx.scale(scale,scale);ctx.font='12px "Microsoft YaHei",sans-serif';
 const width=w-left-right; xpos=i=>left+(d.t[i]-t0)*width/span;
 const panels=[[d.x,A[0],B[0]],[d.y,A[1],B[1]],[null,A[2],B[2]]];
 const step=(h-31)/3;
 panels.forEach((data,j)=>{
  const top=step*j+23,bottom=step*(j+1)-10, values=data.filter(Boolean).flat();
  const mn=j===2?0:Math.floor((Math.min(...values)-1)/4)*4,mx=Math.ceil((Math.max(...values)+1)/4)*4, yp=v=>bottom-(bottom-top)*(v-mn)/(mx-mn);
  ctx.fillStyle='#3d5366';ctx.textAlign='left';ctx.fillText(['横坐标 / px','纵坐标 / px','角误差 / °'][j],left,top-9);
  [mn,(mn+mx)/2,mx].forEach(v=>{
   let y=yp(v);ctx.strokeStyle='#dbe5ed';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-right,y);ctx.stroke();
   ctx.textAlign='right';ctx.fillText(String(v),left-8,y+4)
  });
  data.forEach((a,k)=>{if(!a)return;
   ctx.beginPath();ctx.strokeStyle=colors[k];ctx.lineWidth=k?1.26:1.7;
   a.forEach((v,i)=>{const x=xpos(i),y=yp(v);if(!i||d.t[i]-d.t[i-1]>30000)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();
   ctx.beginPath();ctx.fillStyle=colors[k];ctx.arc(xpos(idx),yp(a[idx]),3.7,0,2*Math.PI);ctx.fill()
  });
 });
 ctx.beginPath();ctx.moveTo(xpos(idx),19);ctx.lineTo(xpos(idx),h-38);ctx.strokeStyle='#7c909f';ctx.lineWidth=1;ctx.stroke();
 ctx.textAlign='center';ctx.fillStyle='#526678';const nt=w<550?4:8;
 for(let i=0;i<=nt;i++)ctx.fillText((span*i/nt/1e6).toFixed(1)+'s',left+(w-left-right)*i/nt,h-12);
 slide.value=idx;
 $('time').textContent='第 '+(idx+1)+' / '+d.t.length+' 点　设备时间 '+d.t[idx]+' μs';
 $('instant').innerHTML=[['人工中心','man',d.x,d.y,null],['从头训练','sc',...A],['EBV 后训练','po',...B]].map(([name,c,x,y,e])=>'<tr class="'+c+'"><td>'+name+'</td><td>'+f(x[idx])+'</td><td>'+f(y[idx])+'</td><td>'+(e?f(e[idx]):'—')+'</td></tr>').join('');
}
function at(event){
 const t=t0+(event.clientX-plot.getBoundingClientRect().left-left)*span/(w-left-right);
 let i=0;while(i<d.t.length-1&&2*t>d.t[i]+d.t[i+1])i++;if(i!==idx){idx=i;draw()}
}
plot.onpointermove=at;plot.onpointerdown=at;slide.oninput=()=>{idx=Number(slide.value);draw()};
rec.onchange=size.onchange=seed.onchange=change;window.onresize=draw;change();
</script></body></html>"""
    (P/'viewer.html').write_text(html.replace('__DATA__',json.dumps(records,separators=(',',':'),allow_nan=False)),encoding='utf-8')
if __name__=='__main__':main()
