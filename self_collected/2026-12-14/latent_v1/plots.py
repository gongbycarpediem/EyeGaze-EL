from common import *
from aggregate import get,SEEDS
os.environ['MPLCONFIGDIR']=str(P/'.mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.ticker import MaxNLocator
D=P/'report'
for name in ['msyh.ttc','msyhbd.ttc']:fontManager.addfont('C:/Windows/Fonts/'+name)
plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),'font.size':10,
    'axes.titleweight':'bold','text.color':'#153249','axes.titlecolor':'#153249','axes.spines.right':False,'axes.spines.top':False,
    'axes.spines.left':False,'axes.edgecolor':'#d3dfe5','xtick.color':'#3d566a','ytick.color':'#3d566a','axes.unicode_minus':False})
def clean(a):
    a.grid(axis='y',c='#e3eaf0');a.set_axisbelow(True);a.tick_params(length=0,pad=8)
def results():
    table=get(D/'summary.csv');rec=get(D/'records.csv');h=get(D/'curves.csv')
    fig,ax=plt.subplots(1,2,figsize=(12.2,5.6),dpi=155)
    fig.subplots_adjust(left=.068,right=.963,top=.73,bottom=.24,wspace=.25)
    fig.text(.041,.91,'真实录制上的视线方向误差',fontsize=18,weight='bold')
    fig.text(.041,.846,'同一位受试者的左眼  /  三个随机种子  /  第 032–040 段共 7,349 点  /  全量计分',color='#486276',fontsize=11)
    a,b=ax;clean(a);clean(b)
    a.set_title('不同输出的后段均值（°）',loc='left',pad=15)
    arms=['previous','optical','personalized','causal']
    for j,k in enumerate(arms):
        row=next(v for v in table if v['split']=='late' and v['method']==k)
        m=float(row['deg']);s=float(row['sd'])
        co=['#64798c','#6488bb','#4978a9','#008775'][j]
        a.errorbar(j,m,yerr=s,capsize=5,ms=8,fmt='o',c=co,lw=2)
        a.annotate(f'{m:.2f}',(j,m+s),xytext=(0,8),textcoords='offset points',ha='center',weight='bold',color=co)
    a.set_xlim(-.5,3.5);a.margins(y=.32);a.yaxis.set_major_locator(MaxNLocator(6))
    a.set_xticks(range(4),['旧模型','新模型\n光轴映射','加个人偏移','加时序滤波\n完整输出'])
    b.set_title('各录制段的变化，正值表示误差降低（°）',loc='left',pad=15)
    sub=[r for r in rec if int(r['record'])>=32];v=[float(r['gain']) for r in sub]
    b.bar([r['record'] for r in sub],v,color=['#008775' if x>0 else '#bd6748' for x in v],width=.68);b.axhline(0,c='#698198',lw=1)
    b.yaxis.set_major_locator(MaxNLocator(6));b.margins(y=.16)
    b.set_xlabel('录制编号',labelpad=9)
    fig.text(.041,.065,'左图误差线为三次训练的样本标准差。右图为旧模型减去完整输出。角度参照人工瞳孔中心和同一临时球面标定。',color='#52687b')
    fig.savefig(D/'real.png');plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(12.2,5.6),dpi=150)
    fig.subplots_adjust(left=.07,right=.96,top=.73,bottom=.225,wspace=.24)
    fig.text(.04,.91,'训练数据退火与疑似异常片段',weight='bold',fontsize=18)
    fig.text(.04,.845,'训练共 20 轮。仅用第 13–20 轮的真实验证误差选择权重。右图统计来自训练段，未筛除任何测试点。',fontsize=11,color='#486276')
    for axis in (a,b):clean(axis)
    a.set_title('每轮真实训练样本占比',pad=15,loc='left')
    q=np.arange(1,21);y=np.array([float(row['real_fraction']) for row in h if row['seed']=='42'])*100
    a.bar(q,100-y,bottom=y,color='#d3e4f1',label='合成');a.bar(q,y,color='#008775',label='真实')
    a.set_xticks([1,4,8,12,16,20]);a.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=2,frameon=False)
    b.set_title('各训练段排除出主干损失的比例',pad=15,loc='left')
    info=get(DATA/'em_by_record.csv')
    x=np.array([int(s['record']) for s in info]);den=np.array([int(s['n']) for s in info])
    bottom=np.zeros(len(info))
    for k,co,title in [('annotation','#4775a1','标注异常'),('off_target','#cd8551','偏离目标'),('blink_like','#8b69b7','疑似眨眼')]:
        y=100*np.array([int(s[k]) for s in info])/den
        b.bar(x,y,bottom=bottom,color=co,label=title);bottom+=y
    b.set_xticks([1,4,7,10,13,16,19,22,28,31]);b.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=3,frameon=False)
    fig.text(.04,.029,'另有 3 点因跟随概率偏低排除。隐状态属于训练模型推断，尚无独立的眨眼与注意力标注。',color='#52687b')
    fig.savefig(D/'training.png');plt.close(fig)
if __name__=='__main__':results()
