"""A functional probe of the continuous readout independent of screen labels."""
from cc_verify import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw():
    W=dict(np.load(DEST/'mapper.npz'))
    yaw=np.linspace(-38,38,3801)
    theta=np.deg2rad(yaw)
    x=np.stack([np.sin(theta),np.zeros_like(theta),np.cos(theta)],axis=-1)
    y=mapped(x,W,[8101,8201])
    yaw2=np.rad2deg(np.arctan2(y[:,0],y[:,2]))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':11})
    fig,axs=plt.subplots(2,1,sharex=True,figsize=(9.2,7),gridspec_kw={'height_ratios':[2,1]})
    ink='#17273b'
    live='#007174'
    fig.subplots_adjust(top=.80,left=.13,right=.95,hspace=.17,bottom=.17)
    fig.text(.105,.917,'连续输入经过网络后，输出在部分方向出现平台',fontsize=17,weight='bold',color=ink)
    fig.text(.105,.855,'固定垂直角为 0°，以 0.02° 的步长改变水平角。曲线取两组训练的输出均值。',color='#465672')
    ax,bx=axs
    ax.plot(yaw,yaw,'--',lw=1.7,color='#617183',label='输入与输出相等')
    ax.plot(yaw,yaw2,lw=2,color=live,label='网络输出')
    ax.set_ylabel('输出水平角（°）',color=ink)
    ax.legend(frameon=False,loc='upper left')
    bx.plot(yaw,yaw2-yaw,lw=1.9,color=live)
    bx.axhline(0,color='#617183',lw=.8)
    bx.set_ylabel('输出减输入（°）',color=ink)
    bx.set_xlabel('输入水平角（°）',color=ink)
    bx.set_xlim(-38,38)
    for panel in axs:
        panel.spines[['top','right']].set_visible(False)
        panel.spines[['bottom','left']].set_color('#9aa8b7')
        panel.tick_params(colors='#465672')
        panel.grid(True,lw=.65,color='#dce3ea')
        panel.set_axisbelow(True)
    fig.text(.105,.034,'此图只测最后一层对人工输入的响应。绘图未使用屏幕标注，也未改变任何帧的评分。',color='#465672',fontsize=10)
    fig.savefig(HERE/'LNN_response.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':draw()
