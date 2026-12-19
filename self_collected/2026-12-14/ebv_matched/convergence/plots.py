"""Draw the completed data-quantity comparison and convergence curves."""
from pathlib import Path
import os, csv
P=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(P/'.mpl')
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.lines import Line2D
def read(n):
    with (P/(n+'.csv')).open('r',encoding='utf-8-sig') as src:return list(csv.DictReader(src))
for font in ['msyh.ttc','msyhbd.ttc']:fontManager.addfont('C:/Windows/Fonts/'+font)
plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
    'font.size':11,'axes.unicode_minus':False,'text.color':'#162b3c','axes.labelcolor':'#405467',
    'xtick.color':'#415669','ytick.color':'#415669','axes.titlecolor':'#142b40','axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#d3dce4'})
def clean(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e8ee',lw=1)
    ax.tick_params(length=0,pad=8)
sizes=['half','two_thirds','three_quarters'];labels=['1/2','2/3','3/4']
arms=['scratch','post'];names=['从头训练','EBV 后训练']
colors=['#286395','#008473'];marks=['o','s']
seeds=[42,43,44]
def main():
    rows=read('runs');curves=read('curves')
    assert len(rows)==18
    def mat(key,arm):
        return np.array([[float(next(r for r in rows if r['arm']==arm and r['size']==s and int(r['seed'])==seed)[key]) for s in sizes] for seed in seeds])
    fig,axes=plt.subplots(1,2,figsize=(12,5.95),dpi=160)
    fig.subplots_adjust(left=.078,right=.955,bottom=.21,top=.72,wspace=.28)
    fig.text(.048,.917,'训练数据量与后段角误差',fontsize=19,fontweight='bold')
    fig.text(.048,.85,'第 032–040 段  /  7,349 个相同时间点  /  三组嵌套抽样  /  单位为度',color='#53687b')
    x=np.array([.5,2/3,.75])
    arr=[mat('late_deg',a) for a in arms]
    for a in axes:
        clean(a)
        a.set_xlim(.455,.793)
        a.set_xticks(x,labels)
    a=axes[0]
    a.set_title('各档平均误差，越低越好',loc='left',pad=16,fontsize=13)
    for j,g in enumerate(arr):
        a.errorbar(x+(-.003 if j==0 else .003),g.mean(0),yerr=g.std(0,ddof=1),color=colors[j],lw=2.5,marker=marks[j],ms=7,capsize=5,elinewidth=1.55,label=names[j])
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.margins(y=.18)
    a.legend(loc='upper left',bbox_to_anchor=(-.04,-.13),ncol=2,frameon=False,fontsize=10)
    a=axes[1];delta=arr[0]-arr[1]
    a.set_title('后训练收益，正值表示后训练更好',loc='left',pad=16,fontsize=13)
    a.axhline(0,color='#60788d',lw=1,ls='--')
    for h,(seed,g) in enumerate(zip(seeds,delta)):
        a.plot(x,g,marker=['o','s','^'][h],color=['#db8043','#7179bf','#6898ac'][h],lw=1.4,alpha=.85,label=str(seed))
    a.plot(x,delta.mean(0),marker='D',color='#182c3b',lw=2.6,ms=6,label='平均')
    a.margins(y=.16)
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.legend(loc='upper left',bbox_to_anchor=(-.04,-.13),ncol=4,frameon=False,fontsize=10,columnspacing=1.25)
    fig.text(.048,.029,'左图误差线为三次运行的样本标准差。右图为同一种子下从头训练误差减去后训练误差。采用临时球面标定。',fontsize=9,color='#53687b')
    fig.savefig(P/'comparison.png');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7.1),dpi=145,sharey=True,sharex=True)
    fig.subplots_adjust(left=.075,right=.977,bottom=.14,top=.80,wspace=.12,hspace=.37)
    fig.text(.042,.92,'收敛检查  /  每轮验证角误差',fontsize=18,fontweight='bold')
    fig.text(.042,.86,'圆点标记各次训练的最佳验证轮次。最后一个点代表满足停止条件的轮次。',color='#53687b')
    for row,arm in enumerate(arms):
        for col,size in enumerate(sizes):
            a=axes[row,col];clean(a)
            for si,seed in enumerate(seeds):
                subset=[r for r in curves if r['arm']==arm and r['size']==size and int(r['seed'])==seed]
                x=[int(r['epoch']) for r in subset];y=[float(r['val_deg']) for r in subset]
                c=['#b55e25','#675fba','#008473'][si]
                a.plot(x,y,c=c,lw=1.5,label=str(seed));a.scatter(x[np.argmin(y)],min(y),c=c,s=32,zorder=4)
            a.set_title(names[row]+'   '+labels[col],loc='left',fontsize=12)
            if not col:a.set_ylabel('角误差（°）')
            if row:a.set_xlabel('训练轮次')
            a.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    handles,txt=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,txt,ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.97,.966))
    fig.savefig(P/'curves.png');plt.close(fig)
if __name__=='__main__':main()
