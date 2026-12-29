"""Static local figures for the research report."""
from p4735_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4735')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':125})
p=['#09746d','#bf5023','#3d5a97','#8694a1']
def up():
    a=read(R/'qwen_results.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4.55))
    names=['阻断后','补选头','补 MLP','联合补回']
    for i,r in enumerate(a['balanced']):
        b=r['sets']['balanced'];h=b['causal']
        x=np.arange(4)+(i-1)*.245
        v=[100*h[k]['flip']/r['n'] for k in ['NR','head','mlp','both']]
        axes[0].bar(x,v,.225,color=p[i])
        y=[100*b['sign'][k]['accuracy'] for k in ['C','0','8','14']]
        axes[1].plot(np.arange(4),y,marker=['o','s','^'][i],color=p[i],label=f"{r['unit']}  ·  {r['n']} 题")
        axes[1].text(3.08,y[-1],f'{y[-1]:.1f}%',va='center',color=p[i],fontsize=9)
    axes[0].set_xticks(range(4),names);axes[0].set_ylabel('Up 符号错误率（%）',fontsize=9)
    axes[0].set_title('上游真实写入救援',fontsize=11,pad=10)
    axes[1].set_xticks(range(4),['共同项','嵌入','hs[8]','hs[14]']);axes[1].set_xlim(-.15,3.65);axes[1].axhline(50,color=p[3],ls=':',lw=.8)
    axes[1].set_title('提前预测自然 Up 符号',fontsize=11,pad=10);axes[1].set_ylabel('预测正确率（%）',fontsize=9)
    for ax in axes:ax.tick_params(labelsize=9)
    fig.text(.035,.92,'Qwen   /   B29–32 与 B34 单元符号',fontsize=14,weight='bold')
    fig.legend(*axes[1].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.99,.991),fontsize=9,frameon=False,ncol=3)
    fig.text(.04,.04,'每个单元在每个问法内正负等量抽取。左图保留其他层的扰动，右图预测时看不到测试题的深层激活。',fontsize=9)
    fig.subplots_adjust(top=.78,bottom=.18,wspace=.25,left=.08,right=.985)
    fig.savefig(R/'up.png');plt.close(fig)
def glm():
    y=np.load(R/'shapley.npz');delta=y['delta'];phi=y['phi']
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.7))
    for j,(i,n)in enumerate([(1283,'lab coat'),(1287,'tuxedo'),(1291,'error icon')]):
        x=np.arange(4)+(j-1)*.245
        vals=delta[[0,21,42,63],1,i]
        axes[0].bar(x,vals,.22,color=p[j],label=n)
        axes[1].bar(np.arange(6)+(j-1)*.245,phi[:,1,i],.22,color=p[j])
    axes[0].set_xticks(range(4),['全钳制','仅注意力','仅 MLP','全放开'])
    axes[1].set_xticks(range(6),['37 A','37 M','38 A','38 M','39 A','39 M'])
    for ax in axes:ax.axhline(0,color='#46555f',lw=.85);ax.tick_params(labelsize=9)
    axes[0].set_title('改变后续响应，固定 8436 写入',fontsize=11,pad=11)
    axes[1].set_title('64 格平均边际贡献（Shapley）',fontsize=11,pad=11)
    axes[0].set_ylabel('灰色相对分差的正负剂量差',fontsize=9)
    fig.text(.035,.92,'GLM 8436   /   末三块怎样改变读取方向',fontsize=14,weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.99),frameon=False,ncol=3,fontsize=9)
    fig.text(.035,.035,'仅展示历史 3 个反转例的第二种原问法、1 倍剂量。A 表示注意力，M 表示 MLP。钳制使用同题零剂量时的写入。',fontsize=9)
    fig.subplots_adjust(top=.78,bottom=.18,left=.08,right=.985,wspace=.22)
    fig.savefig(R/'factor.png');plt.close(fig)
if __name__=='__main__':
    up()
    if (R/'shapley.npz').exists():glm()
