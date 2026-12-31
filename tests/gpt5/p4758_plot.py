from p4758_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4758')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

s=read(R/'conclusion.json')
fig,axes=plt.subplots(2,2,figsize=(13,8.6))
fig.subplots_adjust(left=.075,right=.97,top=.795,bottom=.147,wspace=.24,hspace=.575)
colors=['#11659c','#ae4d26','#007767']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
titles=['末位词与场景交互方向的跨句式相似度优势','目标义相对另一场景义的分差','联合消融造成的分差损失','按预测剂量补写后的全词表分差增量']
for i,(ax,title) in enumerate(zip(axes.flat,titles)):
    ax.set_title(title,loc='left',pad=13);ax.axhline(0,color='#567080',lw=.7);ax.grid(axis='y',alpha=.18)
    ax.set_xticks(range(9),['0','4','8','14','20','倒七','倒三','末块前','输出']) if i<2 else ax.set_xticks(range(3),[['全词表','同词异义','同景异词'],['胜受损','胜错族','胜随机']][i-2])
    ax.tick_params(length=0,pad=6,labelsize=9)
for j,k in enumerate(MODELS):
    a=s['scores'][k];tr=list(a['trace'].values());p=a['primary']['ci']
    for i,ax in enumerate(axes.flat):
        if i<2:
            data=np.array([(v['state'][-1]or {'gap':[np.nan]*3})['gap'] if i==0 else v['sense']for v in tr])
            ax.plot(data[:,0],label=names[j],color=colors[j],marker='os^'[j],lw=1.6,ms=4)
            ax.fill_between(range(9),data[:,1],data[:,2],alpha=.08,color=colors[j])
        else:
            q=np.array([p[n]for n in [['loss','sense','word'],['gain','shift','random']][i-2]])
            ax.set_xlim(-.45,2.45)
            ax.errorbar(np.arange(3)+(j-1)*.19,q[:,0],yerr=np.abs(q[:,1:]-q[:,:1]).T,color=colors[j],fmt='os^'[j],capsize=3)
fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.975,.962))
fig.text(.04,.93,'P4758    词与场景的交互如何影响自然续写',fontsize=16,weight='bold')
fig.text(.04,.87,'48 个留出家族，每族两词、两场景。上排追踪共享末位 of 的状态和读出，下排只在该位置消除两层指定神经元群的交互写入。')
fig.text(.04,.059,'左上为同族减错族余弦，零向量留空。右上为输出头近似读出，仅末点为终值。误差范围为词族重采样的 95% 区间。')
fig.text(.04,.026,'全词表分差用两个标志词中的最高分减其余词元的最高分。标志词之外也有合理表达，翻转须结合续文判读。')
fig.savefig(R/'paths.png')
