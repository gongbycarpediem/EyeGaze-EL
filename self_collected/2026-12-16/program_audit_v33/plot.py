"""Plot two recorded traces; run after audit.py. No captured face imagery."""
import io,os,zipfile,csv,sys
from pathlib import Path
out=Path(__file__).resolve().parent
if os.name=='nt':os.environ['PATH']=str(Path(sys.prefix)/'Library'/'bin')+os.pathsep+os.environ.get('PATH','')
os.environ['MPLCONFIGDIR']=str(out/'.mpl')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt

z=zipfile.ZipFile(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'/'EyeExperiment_v3.3.zip')
prefix='EyeExperiment_v3.3/dataset/subjects/subject_000001/success/'
m=np.loadtxt(z.open(prefix+'record_016/events_manual_pupil_sliding_smooth_245ms.csv'),delimiter=',',skiprows=1)
p=np.loadtxt(z.open(prefix+'record_014/presentation.csv'),delimiter=',',skiprows=1,usecols=(0,1,2,3,4))
m=m[(m[:,0]>=1016)&(m[:,0]<=1066)]
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,'text.color':'#19304B','axes.labelcolor':'#475F74','xtick.color':'#4B5F74','ytick.color':'#4B5F74'})
navy,blue,orange,teal='#183654','#2558A7','#CA4319','#057A76'
fig,(a,b)=plt.subplots(2,1,figsize=(11,7.3),dpi=140)
fig.subplots_adjust(left=.094,right=.972,bottom=.116,top=.84,hspace=.85)
fig.text(.043,.937,'一次标注跳点与一次显示卡顿',fontsize=20,fontweight='bold')
fig.text(.044,.892,'EyeExperiment v3.3   /   正式录制日志与存档坐标   /   两张图使用各自的时间轴',fontsize=11,color='#53697F')
for ax in (a,b):
    for side in ['top','right','left','bottom']:ax.spines[side].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#DCE3EC',lw=.9)
    ax.set_axisbelow(True)
a.set_title('016    相邻三次标记相隔各 5 ms，横坐标来回跳了 11.8 px',loc='left',fontsize=13,pad=9,fontweight='bold')
a.axvspan(1039.5,1042.5,color='#FFF1DE')
a.plot(m[:,0],m[:,4],color=blue,marker='o',markersize=3.3,lw=1.1,label='原始标注')
a.plot(m[:,0],m[:,6],color=teal,lw=2.3,label='245 ms 拟合')
a.scatter([1040,1041,1042],[76.6,88.4,76.6],color=orange,s=34,zorder=5)
a.annotate('88.4',xy=(1041,88.4),xytext=(1041,89.65),ha='center',color=orange,fontsize=10)
a.annotate('76.6',xy=(1040,76.6),xytext=(1041,74.75),ha='center',color=orange,fontsize=10)
a.set(xlim=(1016,1066),ylim=(74,91),xticks=[1016,1021,1026,1031,1036,1041,1046,1051,1056,1061,1066],yticks=[76,80,84,88],ylabel='瞳孔横坐标（px）',xlabel='标注帧号（帧号每增加 1 对应 5 ms，折线连接已有标记）')
a.legend(ncol=2,loc='upper right',bbox_to_anchor=(1.01,1.24),frameon=False,fontsize=10)
b.set_title('014    帧号 55 的显示调用耗时 1.466 秒，此后提交时间持续落后',loc='left',fontsize=13,pad=11,fontweight='bold')
b.plot(p[:,0],p[:,4]/1000,lw=2.3,color=blue)
b.fill_between(p[:,0],0,p[:,4]/1000,color='#ECF2FC')
b.axvline(55,color=orange,ls='--',lw=1.3)
b.scatter(60,p[60,4]/1000,color=orange,s=34,zorder=5)
b.text(66,1.55,'最大迟到 1.498 秒',color=orange,fontsize=10)
b.text(268,.83,'结束时仍晚约 1.1 秒',color=blue,fontsize=10,ha='right')
b.set(xlim=(0,271),ylim=(-.04,1.78),xticks=[0,30,55,90,120,150,180,210,240,271],yticks=[0,.5,1,1.5],xlabel='刺激提交帧号（每秒 30 帧，含重复播放）',ylabel='提交前相对计划迟到（秒）')
fig.text(.045,.02,'上图的平滑值会受附近跳点影响。下图只记录软件提交时间，无法据此确定屏幕实际发光时刻或眼动延迟。',color='#526880',fontsize=10)
fig.savefig(out/'evidence.png',facecolor='white')
