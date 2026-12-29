"""Offline scientific figures for the local phase record."""
from p4740_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4740')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':132})
names=['Qwen 9998','GLM 8436','Llama 7726']
m=[read(R/(t+'_metrics.json'))for t in MODELS]
v=[read(R/(t+'_gain.json'))for t in MODELS]
p=['#08766a','#cb552d','#3758a0']
def main():
    fig,A=plt.subplots(1,3,figsize=(13,4.75))
    fig.subplots_adjust(top=.72,bottom=.24,left=.065,right=.975,wspace=.32)
    fig.suptitle('从预报分差到预报赢家    P4740  ·  每模型 384 个物体 × 8 问',fontsize=15,y=.98,fontweight='bold')
    for i,(r,ax) in enumerate(zip(m,A)):
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for j,item in enumerate(m):
            if i==0:
                a=[100*item['main'][k]['relative']for k in ['D','S','J','shift']]
                ax.bar(np.arange(4)+.245*(j-1),a,width=.23,color=p[j],label=names[j])
                ax.set_xticks(range(4),['起点','斜率','终点','格式迁移'])
                ax.axhline(0,color='#75889a',lw=.7)
                ax.set_title('相对基线的平方减误率 (%)')
            if i==1:
                a=[100*item['grid'][k][-1]/3072 for k in ('p14','14n4','14n8','14n16','14n32')]
                ax.plot(range(5),a,marker='os^'[j],lw=2,color=p[j])
                ax.set_xticks(range(5),['0','4','8','16','32'])
                ax.set_xlabel('校准物体数');ax.set_title('终点赢家命中率 (%)')
            if i==2:
                q=item['events']['all']
                a=[q[k]['correct'] for k in ('few','trueD','knownZ','linear')]
                z=q['few']['flips']
                xs=np.arange(4)+.26*(j-1)
                ax.bar(xs,a,width=.235,color=p[j])
                for x,y in zip(xs,a):ax.text(x,y+.16,str(y),ha='center',va='bottom',fontsize=9)
                ax.set_xticks(range(4),['提前','真起点','再给真剂量','均用真值'],fontsize=9)
                ax.set_title('两端赢家都预测对的翻转题数')
    A[2].set_ylim(0,max(x['events']['all']['few']['flips']for x in m)*1.22+1)
    fig.legend(*A[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
    fig.text(.5,.04,'起点、斜率、终点比较 16 物校准与零校准。格式迁移比较共享位移与不动。右图后 3 组含真实读数，仅供诊断。',ha='center',fontsize=10)
    fig.savefig(R/'competition.png');plt.close(fig)
    fig,A=plt.subplots(1,3,figsize=(13,4.7))
    fig.subplots_adjust(top=.72,bottom=.22,left=.065,right=.975,wspace=.33)
    fig.suptitle('改变最后一个引号，神经元的下游作用如何变化？',fontsize=15,y=.98,fontweight='bold')
    for ax in A:
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.axhline(0,lw=.8,color='#75889a')
    for j,(r,t) in enumerate(zip(m,v)):
        keys=[k for k in r['trace']if k.startswith('hs')];at=len(keys)-6
        y=[r['trace'][k]['recovery']*100 for k in keys[:at+1]]
        A[0].plot(np.arange(len(y)),y,color=p[j],lw=2,label=names[j])
        A[0].scatter([at],[y[-1]],c=p[j],marker='os^'[j])
        A[1].bar(np.arange(3)+.25*(j-1),[100*r['format'][k]['R_S']for k in ('shared','rand','back')],color=p[j],width=.235)
        A[2].plot(range(6),100*np.cumsum(t['trace']['within_format']['gain']),marker='os^'[j],lw=2,color=p[j])
    A[0].set_title('末位状态格式差恢复率 (%)');A[0].set_xlabel('自然前向 hs 层号')
    A[1].set_title('对侧斜率相对不动的减误率 (%)');A[1].set_xticks(range(3),['共享方向','等幅正交','反向'])
    A[2].set_title('个体格式增益差累计投影 (%)');A[2].set_xticks(range(6),['目标块','+1','+2','+3','+4','+5'])
    fig.legend(*A[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
    fig.text(.5,.035,'左图用独立 16 物的平均格式差。中图为原模型干预。右图扣除同框均值，使用中间状态近似读出，末点按定义为 100%。',ha='center',fontsize=10)
    fig.savefig(R/'gain.png');plt.close(fig)
if __name__=='__main__':main()
