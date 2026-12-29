"""Local report figures only."""
from p4734_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4734')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
colors=['#007870','#c85720','#385196','#89748c']
def pumpkin():
    u=np.load(R/'qwen/map.npz');case=read(R/'qwen_diagnostics.json')['rows'][0];i=case['i']
    fig,axs=plt.subplots(1,2,figsize=(11,4.9))
    fig.text(.04,.92,'南瓜果肉   /   9998 的激活反转，下游对白色的响应方向不变',fontsize=14,weight='bold')
    x=np.arange(13,35)
    for j,label in enumerate(('原始','阻断选头')):
        e=j*3
        v=u['T'][:,:,e,i,3].sum(1)
        y=u['gu'][e,i,3]-np.r_[v.sum(),v.sum()-v.cumsum()]/u['rms'][e,i,0]
        axs[0].plot(x,y,color=colors[j],label=label,marker='o',markersize=3)
        axs[0].text(34.7,y[-1],f'{y[-1]:+.2f}',color=colors[j],fontsize=9,va='center')
        m=case['m'];key=['clean0','hurt0'][j]
        y=[m[key+k] for k in ['highm','lowm','zero','lowp','highp']]
        axs[1].plot([-1,-.25,0,.25,1],y,color=colors[j],label=label,marker='o',markersize=5)
        axs[1].scatter([case['z'][j]/case['amp']],[m[['natural','NR'][j]]],marker='*',s=155,c=colors[j],edgecolors='white',lw=.7,zorder=5)
    axs[0].set_xlim(13,38)
    axs[0].set_xticks([13,16,20,24,28,32,34])
    axs[0].set_xlabel('完成的块（B34 只含注意力）')
    axs[0].set_title('上游写入对最终 Up 的累积贡献',fontsize=11,pad=13)
    axs[1].set_title('固定接收状态，单独设置 9998 的乘积',fontsize=11,pad=13)
    axs[1].set_ylabel('白色分数减另十色均值')
    axs[1].set_xlabel('写入剂量（1 对应激活 37.36，星号为原值）')
    for ax in axs:
        ax.axhline(0,color='#667681',lw=.7);ax.legend(fontsize=9,frameon=False);ax.tick_params(labelsize=9)
    fig.subplots_adjust(left=.067,bottom=.205,right=.985,top=.79,wspace=.28)
    fig.text(.04,.035,'Qwen3-14B   ·   每条轨迹用本条件 B34 实际 RMS 作分母。右图按实测剂量连线。两种状态的首选都为橙色。',fontsize=9)
    fig.savefig(R/'pumpkin.png');plt.close(fig)
def compare():
    fig,axs=plt.subplots(1,3,figsize=(11.3,4.1))
    labels=['预测差值','预测全值','只补真 Up','只补真 Gate','真三单元','真 32 单元']
    for tag,ax in zip(MODELS,axs):
        r=read(R/f'{tag}_results.json')['strata']['plant']['arms']
        gain=[100*(1-r[k]['E']/r['NR']['E'])for k in ['delta14','fill14','up','gate','true3','true32']]
        ax.barh(labels,gain,color=[colors[0]if g>0 else colors[1] for g in gain],height=.6)
        ax.axvline(0,color='#364758',lw=.85)
        ax.set_xlim(min(0,min(gain))-.21*np.ptp(gain),max(0,max(gain))+.24*np.ptp(gain))
        for i,x in enumerate(gain):ax.text(x+np.sign(x)*.02*np.ptp(gain),i,f'{x:+.1f}',va='center',ha='left' if x>=0 else 'right',fontsize=8)
        ax.invert_yaxis();ax.set_title(tag,fontsize=11);ax.tick_params(labelsize=8)
    fig.subplots_adjust(top=.78,bottom=.19,wspace=.5,left=.09,right=.98)
    fig.text(.03,.91,'185 属花色响应   /   阻断物名和属性读取后的十一色误差降幅（%）',fontsize=14,weight='bold')
    fig.text(.03,.046,'绿色表示更接近原输出。各模型横轴独立。预测用 hs[14]，真实回填为诊断。包含原答错误的题。',fontsize=9)
    fig.savefig(R/'compare.png');plt.close(fig)
if __name__=='__main__':
    pumpkin()
    if (R/'llama_results.json').exists():compare()
