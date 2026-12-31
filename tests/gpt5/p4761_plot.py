from p4761_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4761')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

data=read(R/'conclusion.json')['models']
geo=read(R/'geometry.json')
fig,axes=plt.subplots(2,2,figsize=(13.4,8.6))
fig.subplots_adjust(left=.1,right=.97,top=.82,bottom=.15,wspace=.24,hspace=.57)
fig.text(.048,.942,'同一个词换了意思，哪条路径能把它救回来？',fontsize=18,weight='bold')
fig.text(.048,.895,'P4761    /    32 个新词 × 两义    /    误差线按词配对重采 4,000 次，显示 95% 区间',fontsize=11)
colors=['#12649a','#ae4d26','#007667']
items=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def dots(ax,rows,labels,title,ylabel):
    for n,(v,c)in enumerate(zip(rows,colors)):
        x=np.arange(len(labels))+.18*(n-1)
        m,l,h=np.asarray(v).T
        ax.errorbar(x,m,yerr=[m-l,h-m],fmt=['o','^','s'][n],color=c,label=items[n],ms=5,capsize=2,lw=1.5)
    ax.set_xticks(np.arange(len(labels)),labels)
    ax.axhline(0,c='#6a7b88',lw=.7)
    ax.grid(axis='y',alpha=.16)
    ax.set_title(title,loc='left',pad=13);ax.set_ylabel(ylabel);ax.margins(x=.1,y=.11)
def cs(names):return [[v['new']['all']['ci'][a]for a in names.split()]for v in data.values()]
dots(axes[0,0],cs('h8_same h8_syn h8_foil h8_syn-foil'),['同词','近义','同类错词','近义 − 错词'],'A    与目标两义差的方向对齐 · hs[8]','余弦或余弦差')
dots(axes[0,1],cs('same syn foil random syn-foil'),['同词','近义','同类错词','随机','近义 − 错词'],'B    等幅等距后，完整释义分差恢复多少？','相对受损的增量或差值 (nat)')
dots(axes[1,0],cs('K0 V0 0K 0V BB'),['提示 K','提示 V','生成 K','生成 V','两期全恢复'],'C    B14 起只恢复目标词的一条路径','相对受损的增量 (nat)')
dots(axes[1,1],[[geo[k][a]['new']['full'] for a in ['h14_last','h20_last',list(geo[k])[-3],'trim']]for k in MODELS],['hs[14]','hs[20]','末层','释义读出'],'D    近义与错词的正负干预产生多相似的响应？','全幅响应余弦')
axes[0,0].legend(frameon=False,loc='lower left',ncol=3,bbox_to_anchor=(-.02,1.12),fontsize=9)
fig.text(.05,.056,'C 其余开关均保持受损。D 使用提示末位及去共同首片、句点的强制释义读出。分差改善不保证自由生成改回正确词义。',fontsize=10)
fig.savefig(R/'paths.png',bbox_inches='tight')
