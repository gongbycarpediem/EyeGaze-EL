"""Acquisition and subset coverage in the coordinate system of the original left eye camera."""
from plots import P,plt,clean,np,Line2D
import zipfile,csv
S=P.parent.parent
def save(name,rows):
    with (P/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    a=np.load(S/'filtered.npz')
    r,t,y=a['I'],a['T'],a['Y'].astype(float)
    with (S/'filtered_records.csv').open(encoding='utf-8-sig') as f:meta=list(csv.DictReader(f))
    assert len(meta)==40
    dt=np.diff(t)[np.diff(r)==0]
    assert np.sum(dt<=10000)==42159 and len(dt)==43208
    widths=np.zeros(len(r),int)
    with zipfile.ZipFile(S/'archives/success.zip') as z:
        for i in range(1,41):
            v=np.loadtxt(z.open(f'success/record_{i:03}/events_manual_pupil_sliding.csv'),delimiter=',',skiprows=1)
            x=v[np.searchsorted(v[:,1],t[r==i])]
            np.testing.assert_array_equal(x[:,1],t[r==i])
            np.testing.assert_array_equal(x[:,1]-x[:,2],x[:,3]-x[:,1])
            widths[r==i]=(x[:,3]-x[:,2])/1000
    assert np.sum(widths==80)==43237 and np.sum(widths==50)==11
    def stats(name,idx):
        v=y[idx];lo,md,hi=np.percentile(v[:,1],[25,50,75])
        return dict(group=name,n=len(idx),recordings=len(np.unique(r[idx])),mx=v[:,0].mean(),my=v[:,1].mean(),
                    median_x=np.median(v[:,0]),median_y=md,y25=lo,y75=hi,
                    rec28_31=int(np.isin(r[idx],[28,29,30,31]).sum()),w80=int(np.sum(widths[idx]==80)),w50=int(np.sum(widths[idx]==50)))
    def rec_stats(name,mask):
        src=[e for e in meta if int(e['record']) in np.unique(r[mask])]
        assert all(e['sync']=='NOT_VALIDATED' for e in src)
        ok=sum(int(e['pass_frames']) for e in src);total=sum(int(e['frames']) for e in src)
        return dict(**stats(name,np.flatnonzero(mask)),position_pass=ok,frames=total,position_rate=ok/total)
    rows=[rec_stats(str(i),r==i) for i in range(1,41)]
    sel=np.isin(r,[24,25])
    agg=[rec_stats('all',r>0),rec_stats('pool',(r<=31)&~sel),rec_stats('early_pool',(r<28)&~sel),
         rec_stats('val',sel),rec_stats('late_cal',(r>=28)&(r<=31)),rec_stats('late',r>=32)]
    save('coverage_record',rows);save('coverage_groups',agg)
    sub=[]
    for seed in [42,43,44]:
        z=np.load(P/f'splits_{seed}.npz')
        for name in ['half','two_thirds','three_quarters']:
            sub.append(dict(seed=seed,**stats(name,z[name])))
    save('coverage_subsets',sub)
    fig,ax=plt.subplots(figsize=(12,5.8),dpi=155)
    fig.subplots_adjust(left=.088,right=.966,top=.735,bottom=.235)
    fig.text(.048,.91,'不同录制段的人工瞳孔纵坐标',fontsize=18,weight='bold')
    fig.text(.048,.842,'圆点为各段中位数，竖线覆盖第 25 至 75 百分位。坐标来自 128 × 128 眼部传感器。',color='#526778')
    clean(ax)
    colors=['#38678d','#b56728','#248373','#784c9e']
    names=['训练候选段 001–023、026–027','验证段 024–025','训练候选兼后段标定 028–031','后段评估 032–040']
    def gr(i):return 3 if i>=32 else (2 if i>=28 else (1 if i in [24,25] else 0))
    ax.set_xlim(.3,40.7)
    for i,row in enumerate(rows,1):
        c=colors[gr(i)]
        ax.vlines(i,row['y25'],row['y75'],lw=2,color=c)
        ax.scatter(i,row['median_y'],s=34,color=c,zorder=4)
    for cut in [23.5,25.5,27.5,31.5]:ax.axvline(cut,color='#bec9d3',ls='--',lw=1)
    ax.set_xticks([1,4,8,12,16,20,24,28,32,36,40])
    ax.set_xlabel('录制编号');ax.set_ylabel('纵坐标（像素）')
    ax.margins(y=.16)
    fig.legend([Line2D([],[],color=c,marker='o',lw=0) for c in colors],names,loc='lower center',bbox_to_anchor=(.5,.061),
               ncol=4,frameon=False,fontsize=10,columnspacing=1.15,handletextpad=.15)
    fig.text(.048,.026,'三档训练样本中来自 028–031 段的比例均为约 8.9%。位置变化可以直接观测，记录未能单独确定其成因。',fontsize=9,color='#53687b')
    fig.savefig(P/'coverage.png');plt.close(fig)
if __name__=='__main__':main()
