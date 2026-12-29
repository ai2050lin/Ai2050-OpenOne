"""Static report, no client assets."""
from p4736_predict import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4736')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})
p=['#08766a','#c44e26','#3758a0','#8694a1']
def plot():
    r=read(R/'glm_results.json')['glm']
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.58,1]})
    fig.subplots_adjust(top=.78,bottom=.21,wspace=.27,left=.06,right=.98)
    fig.suptitle('GLM 8436   /   放开 B38 MLP 后，灰色在十一色中的相对优势如何变化？',fontsize=14,fontweight='bold',y=.97)
    x=np.arange(11)
    for j,(key,label)in enumerate([('new','新物新问 · 640 题'),('oldAnchor','燕尾服 · 旧问 2')]):
        v=r[key]['doses'][1]
        ax[0].bar(x+(j-.5)*.36,v['mean'],.35,color=p[j],label=label)
        ax[1].bar(np.arange(3)+(j-.5)*.36,[v['gray'],-v['opp'],v['effect']],.35,color=p[j])
        ax[1].text(2+(j-.5)*.36,v['effect']+(.008 if j else -.014),f"{v['effect']:+.3f}",ha='center',fontsize=9,color=p[j])
    ax[0].set_xticks(x,list('黑蓝棕灰绿橙粉紫红白黄'));ax[0].get_xticklabels()[3].set_weight('bold')
    ax[0].legend(frameon=False,fontsize=9);ax[0].set_ylim(0,.26)
    ax[1].set_xticks(range(3),['灰色','其余均值','相减']);ax[1].axhline(0,color='#718390',lw=.75);ax[1].set_ylim(-.087,.20)
    for a,k in zip(ax,['各颜色的原始分数响应变化','灰色减去十个竞争色的均值']):
        a.set_title(k,fontsize=11,pad=8);a.tick_params(labelsize=9)
    fig.text(.05,.045,'P4736   ·   正负 1 倍剂量的分数差，再减去钳制 B38 MLP 时的分数差。旧例只作回放，原始分数不等于概率。',fontsize=9)
    fig.savefig(R/'competition.png');plt.close(fig)
    r=read(R/'qwen_results.json')['sets']
    fig,ax=plt.subplots(1,2,figsize=(10.7,4.2))
    fig.subplots_adjust(top=.77,bottom=.24,wspace=.27,left=.06,right=.98)
    fig.suptitle('Qwen 9998   /   能恢复 Up 的符号，能否提前算准写入量？',fontsize=14,fontweight='bold',y=.96)
    k=['NR','axis','perp','rand','whole','minusAxis'];v=[r['near']['arms'][i]['flip']for i in k]
    ax[0].bar_label(ax[0].bar(range(6),v,color=[p[3],p[0],p[2],p[3],p[0],p[1]],width=.64),padding=2)
    ax[0].set_xticks(range(6),['双遮','沿 Up','正交','随机','全量','反向'])
    ax[0].set_ylim(0,88);ax[0].set_title('临界区 214 题 · 补回真实状态后仍变号的题数',fontsize=10)
    x=np.arange(3)
    for j,k in enumerate(['zero','z14','joint']):
        v=[r[s]['arms'][k]['E']for s in ['near','far','new']]
        ax[1].bar_label(ax[1].bar(x+(j-1)*.255,v,width=.25,color=[p[3],p[2],p[0]][j],label=['置零','预测激活','联合预测'][j]),fmt='%.2f',fontsize=8)
    ax[1].set_ylim(0,2.86);ax[1].set_xticks(x,['临界区','非临界区','全部新问']);ax[1].legend(frameon=False,fontsize=9)
    ax[1].set_title('独立的单元置零实验 · 十一色平均平方和误差，越低越好',fontsize=10)
    fig.text(.05,.04,'P4736   ·   左图在 B32 末恢复状态，右图在 B34 恢复单元写入。临界区按训练集绝对 Up 下四分位划定，只用于评分。',fontsize=9)
    fig.savefig(R/'critical.png');plt.close(fig)
def contrast():
    r=read(R/'contrast.json')
    fig,axes=plt.subplots(1,3,figsize=(11.2,4.45),sharey=True)
    fig.subplots_adjust(top=.71,bottom=.23,left=.063,right=.99,wspace=.12)
    fig.suptitle('恢复单个神经元与恢复颜色竞争，需要补回哪些状态？',fontsize=15,fontweight='bold',y=.984)
    for j,(tag,unit) in enumerate(zip(MODELS,['Qwen 9998','GLM 8436','Llama 7726'])):
        v=r[tag]['near'];a=axes[j]
        a.set_title(f"{unit}  ·  {v['n']} 题",fontsize=11)
        for b,(k,label)in enumerate([('axis','沿目标 Up 方向'),('perp','正交余项')]):
            val=np.array(v['gain'][k])*100
            a.bar_label(a.bar(np.arange(2)+(b-.5)*.365,val,width=.35,color=p[b],label=label),fmt='%.1f',padding=2,fontsize=9)
        a.set_xticks([0,1],['Up 误差','十一色误差']);a.set_ylim(0,116)
        a.text(.5,-.24,f"沿轴能量占比 {100*v['energy']:.3f}%",transform=a.transAxes,ha='center',fontsize=9)
    axes[0].set_ylabel('相对双遮降低的误差（%）')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.916),ncol=2,frameon=False)
    fig.text(.05,.025,'P4736   ·   临界区探索性对比。两部分能量不等，不能以恢复率比较单位能量效率。各模型使用独立单元与阈值。',fontsize=9)
    fig.savefig(R/'contrast.png');plt.close(fig)
if __name__=='__main__':plot();contrast()
