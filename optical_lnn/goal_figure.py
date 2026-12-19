"""Plot actual response curves and the scoring window."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=Path(__file__).parent/'one_degree'
x=json.loads((p/'delay.json').read_text())
y=json.loads((p/'lag_fit.json').read_text())
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False
navy='#173251';orange='#bb541f';teal='#076F74'
fig=plt.figure(figsize=(9,4.7),facecolor='white')
fig.text(.09,.905,'眼图中的大幅移视，通常在评分窗口开始前已接近完成',fontsize=15,weight='bold',color=navy)
fig.text(.09,.835,'进度以每次移视前后观测到的稳定方向为基准，不能据此判断眼睛是否看准提示点。',fontsize=9.7,color='#455871')
ax=fig.add_axes([.105,.225,.843,.49])
ax.set_facecolor('#fbfcfd')
ax.set_xlim(0,1500)
ax.set_ylim(-4,110)
ax.axvspan(1000,1500,facecolor='#dbf0e9',alpha=.83)
ax.text(1250,55,'静态评分窗口\n约 1,000–1,500 毫秒',ha='center',va='center',color=teal,fontsize=11)
ax.set_xticks(np.arange(0,1501,250))
ax.set_yticks([0,25,50,75,100])
ax.grid(axis='y',color='#dde4e9',zorder=0)
ax.spines[['right','top']].set_visible(False)
ax.spines[['bottom','left']].set_color('#abc0cd')
ax.tick_params(color='#b2c4d0',labelcolor=navy)
ax.set_ylabel('位移进度（%）',color=navy)
ax.set_xlabel('从记录到提示点切换起经过的时间（毫秒）',color=navy)
t=np.arange(1401)
r=1.-np.exp(-np.maximum(t-y['start_ms'],0)/y['decay_ms'])
ax.plot(t,100*r,lw=2.,color=navy,label='训练组拟合曲线')
ax.scatter(x['time_ms'],100*np.array(x['med_progress']),marker='o',s=28,facecolors='white',
           edgecolors=teal,linewidths=1.1,label='训练组中位值 · 4,102 次',zorder=3)
ax.scatter(x['time_ms'],100*np.array(y['val_progress']),marker='x',s=22,lw=.95,
           c=orange,label='验证组中位值 · 599 次',zorder=4)
ax.legend(loc='lower left',bbox_to_anchor=(-.014,1.00),frameon=False,ncol=3,fontsize=9.4)
fig.text(.09,.045,'两只眼各自计数。模型只用训练组拟合，采样间隔约 40 毫秒。',fontsize=9.5,color='#455871')
fig.savefig(p/'response.png',dpi=148,facecolor='white')
