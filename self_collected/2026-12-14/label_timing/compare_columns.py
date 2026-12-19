"""Inspect columns on a common support. Neither train a model nor recalibrate."""
from pathlib import Path
import sys,zipfile,csv,json,os
P=Path(__file__).resolve().parent
S=P.parent
sys.path.insert(0,str(S))
import angle_eval as ae
import numpy as np
os.environ['MPLCONFIGDIR']=str(P/'.mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def save(fn,rows):
    with (P/fn).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    a=np.load(S/'filtered.npz')
    r,t,y=a['I'],a['T'],a['Y']
    data=[];total=0
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        for i in range(1,41):
            p=f'success/record_{i:03d}/events_manual_pupil_sliding'
            def load(end):return np.loadtxt(z.open(p+end+'.csv'),delimiter=',',skiprows=1)
            raw=load('');b=load('_smooth_245ms')
            np.testing.assert_array_equal(raw,b[:,:6])
            assert np.all(np.diff(raw[:,1])>0)
            j=np.searchsorted(b[:,1],t[r==i])
            total+=len(raw);data.append(b[j])
    table=np.vstack(data)
    np.testing.assert_array_equal(table[:,1],t)
    x=table[:,4:6];s=table[:,6:8];valid=table[:,8]==1
    np.testing.assert_array_equal(x.astype(y.dtype),y)
    np.testing.assert_array_equal(s[~valid],x[~valid])
    assert np.all(table[:,9]==245)
    dist=np.linalg.norm(x-s,axis=1)
    dt=np.diff(t)
    def jumps(z):
        j=(r[1:]==r[:-1])&(dt>0)&(dt<=10000)&(np.linalg.norm(np.diff(z,axis=0),axis=1)>3.00001)
        b=np.r_[False,j[1:]&j[:-1]&(np.linalg.norm(z[2:]-z[:-2],axis=1)<=1.00001),False]
        return np.r_[False,j],b
    jr,br=jumps(x);js,bs=jumps(s)
    def stats(mask,tag):
        return dict(group=tag,n=int(mask.sum()),fit_valid=int(valid[mask].sum()),n_changed=int(np.sum(dist[mask]>0)),
                    mean_delta_px=dist[mask].mean(),median_delta_px=np.median(dist[mask]),delta_gt3=int(np.sum(dist[mask]>3)),
                    raw_jump=int(jr[mask].sum()),smooth_jump=int(js[mask].sum()),raw_return=int(br[mask].sum()),smooth_return=int(bs[mask].sum()))
    rows=[stats(r>0,'all'),stats(~np.isin(r,[24,25,*range(32,41)]),'pool'),stats(np.isin(r,[24,25]),'val'),stats(r>=32,'late')]
    print(total,rows,flush=True)
    save('labels_by_record.csv',rows+[stats(r==k,str(k)) for k in range(1,41)])
    np.savetxt(P/'paired_labels.csv',np.c_[r,table,dist,jr,br,js,bs],delimiter=',',fmt=['%d']*5+['%.3f']*4+['%d']*2+['%.5f']+['%d']*4,
        header='record,frame,device_time_us,start_us,end_us,used_x,used_y,smooth_x,smooth_y,fit_valid,smooth_ms,delta_px,raw_jump,raw_return,smooth_jump,smooth_return',comments='')
    cm=S/'ebv_matched/convergence'
    with (cm/'predictions.csv').open() as f:
        header=f.readline().strip().split(',')
        ar=np.loadtxt(f,delimiter=',')
    cal=json.loads((S/'angular/temporary_calibration.json').read_text())
    checks=[]
    for tag,mask in [('val',np.isin(r,[24,25])),('late',r>=32)]:
        m=cal[tag]['model'];arr=ar[np.isin(ar[:,0],np.unique(r[mask]))]
        np.testing.assert_array_equal(arr[:,:2],np.c_[r[mask],t[mask]])
        xr,sr=ae.rays_for(x[mask],m),ae.rays_for(s[mask],m)
        angle=ae.angles(xr,sr).mean()
        for size in ('half','two_thirds','three_quarters'):
            for arm in ['scratch','post']:
                results=[]
                for seed in (42,43,44):
                    key=f'{size}_{arm}_{seed}_'
                    pair=arr[:,[header.index(key+c) for c in ['x','y']]]
                    pred=ae.rays_for(pair,m)
                    orig=ae.angles(pred,xr).mean();other=ae.angles(pred,sr).mean()
                    assert abs(orig-arr[:,header.index(key+'deg')].mean())<1e-4
                    results.append((orig,other))
                orig,other=np.mean(results,0)
                checks.append(dict(split=tag,size=size,arm=arm,original_deg=orig,smooth_reference_deg=other,delta_deg=other-orig,reference_difference_deg=angle))
    save('fixed_predictions.csv',checks)
    fig,axes=plt.subplots(2,1,figsize=(10.5,5.9),dpi=155,sharex=True)
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    fb=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
    fig.subplots_adjust(top=.79,bottom=.19,hspace=.22,left=.1,right=.967)
    fig.text(.055,.913,'第 016 段的两套瞳孔坐标',fontproperties=fb,fontsize=18,color='#132d42')
    fig.text(.055,.845,'按相同设备时间戳对齐，圆点为文件中实际记录的样本。',fontproperties=font,fontsize=11,color='#415970')
    q=(r==16)&(t>=5135000)&(t<=5470000)
    tx=t[q]/1e6
    assert br[q].any()
    for k,ax in enumerate(axes):
        ax.grid(axis='y',color='#dbe4ed');ax.set_axisbelow(True)
        ax.spines[['top','bottom','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=7,labelcolor='#425970')
        ax.plot(tx,x[q,k],color='#32679a',lw=1.2,marker='o',ms=3.3,label='训练使用的坐标')
        ax.plot(tx,s[q,k],color='#d16a24',lw=2,marker='o',ms=2.5,label='245 ms 平滑坐标')
        ax.axvline(5.295633,ls='--',lw=1.2,color='#647584')
        ax.set_ylabel(('X' if k==0 else 'Y')+' (px)',color='#385066',fontsize=11)
        ax.margins(x=.008,y=.14)
    axes[0].legend(loc='lower right',bbox_to_anchor=(1.02,1.01),ncol=2,frameon=False,prop=font)
    axes[-1].set_xlabel('设备时间（秒）',fontproperties=font,labelpad=7,color='#32455c')
    fig.text(.055,.034,'虚线为标注帧 1041。两组坐标来自相同的 80 ms 事件窗口，平滑结果仅供核对。',fontproperties=font,fontsize=10,color='#415970')
    fig.savefig(P/'example.png');plt.close(fig)
if __name__=='__main__':main()
