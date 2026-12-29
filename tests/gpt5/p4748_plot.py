"""Static local figure. Fraction of the blocked-vs-native margin error removed."""
from p4748_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4748')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
def plot():
    fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.4))
    fig.subplots_adjust(left=.137,right=.969,top=.76,bottom=.2,wspace=.53)
    fig.text(.026,.918,'词内回看受阻后，哪些信息能恢复颜色竞争？',size=18,weight='bold')
    fig.text(.026,.84,'相对阻断路径的十一色分差均方误差降幅（%）    ·    每个模型 3,072 行    ·    线条起点为不做救援',size=10.5)
    for ax,title,idx,labels,limit in [(a,'单物预测写入',[12,13,14,15,16],['训练均值','仅词嵌入','只取共同项','共同 + 个体','错配个体项'],85),
                                      (b,'恢复原模型的实测状态',[6,3,10,7,4],['只换末位入口','只换前缀 KV','只换深层写入','入口 + 写入','前缀 KV + 写入'],117)]:
        ax.set_title(title,loc='left',pad=15)
        for j,(k,name,col)in enumerate(zip(MODELS,['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'],['#2355a4','#008674','#c26221'])):
            e=np.array(read(R/f'{k}_chain.json')['sets']['main']['E'])
            vals=100*(1-e[idx]/e[9]);y=np.arange(5)+(j-1)*.235
            ax.barh(y,vals,height=.192,color=col,label=name)
            for x,h in zip(vals,y):ax.text(x+1.2,h,f'{x:.1f}',va='center',fontsize=8.5)
        ax.set_yticks(np.arange(5),labels)
        ax.invert_yaxis();ax.set_xlim(0,limit);ax.set_xticks(range(0,limit,20))
        ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True);ax.grid(axis='x',alpha=.18)
    fig.legend(*a.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.016,.058),ncol=3,frameon=False)
    fig.text(.026,.031,'P4748    |    同一模型内比较。恢复分差仍可能答错，且自然答案本身也可能有误。左图没有使用测试组共同均值。',size=9,color='#486477')
    fig.savefig(R/'intervention.png',dpi=135);plt.close(fig)
if __name__=='__main__':plot()
