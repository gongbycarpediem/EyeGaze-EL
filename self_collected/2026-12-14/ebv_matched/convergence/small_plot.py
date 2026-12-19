"""Old-boundary check. Calibration variants are not used to choose checkpoints."""
from plots import P,read,plt,clean,np,colors,Line2D,MaxNLocator
def main():
    data=read('small_summary')
    assert [int(r['records']) for r in data]==[8,14,27]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.65),dpi=155)
    fig.subplots_adjust(left=.078,right=.949,bottom=.212,top=.734,wspace=.43)
    fig.text(.045,.919,'小样本训练能复现约 10° 吗？',fontsize=19,weight='bold')
    fig.text(.045,.851,'沿用原验证段 024–027 和后段 032–040  /  从头训练  /  每组 3 次  /  固定 12 轮更新预算',color='#53687b')
    clean(a)
    a.set_title('训练段数与平均角误差（°）',loc='left',fontsize=13,pad=13)
    x=np.array([8,14,27])
    for key,c,title in [('val_deg','#286395','原验证段'),('late_deg','#008473','后段')]:
        y=np.array([float(r[key]) for r in data])
        a.plot(x,y,marker='o',ms=7,lw=2.1,color=c,label=title)
        for i,j in zip(x,y):a.annotate(f'{j:.2f}°',(i,j),xytext=(0,10),textcoords='offset points',ha='center',color=c,fontsize=10,weight='bold')
    a.set_xticks(x,['8 段','14 段','27 段'])
    a.set_ylim(8.95,15.8);a.set_xlim(5.7,29.3)
    a.legend(loc='upper left',bbox_to_anchor=(-.04,-.14),frameon=False,ncol=2,fontsize=10)
    b.set_title('固定 14 段模型预测，仅更换标定段',loc='left',pad=13,fontsize=13)
    y=[float(data[1][k]) for k in ['val_cal20_21_deg','val_deg','val_cal22_23_deg']]
    b.set_axisbelow(True);b.grid(axis='x',color='#e2e8ee');b.tick_params(length=0,pad=7)
    bars=b.barh([2,1,0],y,height=.49,color=['#849aae','#286395','#849aae'])
    b.set_yticks([2,1,0],['020–021','020–023\n原口径','022–023'])
    b.set_xlim(0,15.45);b.set_xticks([0,3,6,9,12,15]);b.set_ylim(-.61,2.61)
    b.bar_label(bars,labels=[f'{v:.2f}°' for v in y],padding=6,fontsize=11,weight='bold')
    b.set_xlabel('原验证段平均角误差（°）',labelpad=9)
    fig.text(.045,.026,'右图中模型、人工瞳孔中心和评估时间点完全相同，平均像素误差均为 3.88 px。更换标定仅用于检查敏感性。',fontsize=9,color='#53687b')
    fig.savefig(P/'small_check.png');plt.close(fig)
if __name__=='__main__':main()
