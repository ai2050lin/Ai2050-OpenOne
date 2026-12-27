"""Offline scientific charts. Rows in a object share one bootstrap weight."""
from p4686_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4686_fonts'
check_write(fontdir,2<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#afbdc6','axes.labelcolor':'#354f64','xtick.color':'#314962',
    'ytick.color':'#314962','text.color':'#173148','axes.titleweight':'bold'})
green,blue,rust,gray,purple='#007a70','#386897','#bd5031','#728698','#69539c'
names=['Qwen3-14B','GLM-4-9B']
def panel(title,subtitle,h=5):
    f,axs=plt.subplots(1,2,figsize=(12,h))
    f.subplots_adjust(top=.727,bottom=.215,left=.082,right=.973,wspace=.265)
    f.text(.032,.904,title,fontsize=16,weight='bold')
    f.text(.032,.817,subtitle)
    for a,n in zip(axs,names):a.set_title(n,pad=12)
    return f,axs
def save(f,key,note):
    f.text(.032,.051,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=145)
    plt.close(f)

def legend(f,axs):
    f.subplots_adjust(top=.66)
    f.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.767),ncol=4,frameon=False,fontsize=9)
    for ax in axs:
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.18)
def run():
    reports=[read(B/f'{tag}_summary.json') for tag in models]
    joint=read(B/'joint.json')
    x=np.arange(4)
    f,axs=panel('同一物体换一个部位词，两个颜色都能答对吗？','留出 35 个内外异色物体。每种问法有 35 组内外问题，每个物体只计一次。')
    for ax,r in zip(axs,reports):
        for j,(label,values,c) in enumerate([('外侧正确',3,blue),('内侧正确',4,green),('两侧都对',2,rust),('两模型两侧都对',None,purple)]):
            y=[v[values]for v in r['behavior']['different'][:4]] if values else joint['byFrame']
            bars=ax.bar(x+.21*(j-1.5),y,.20,label=label,color=c)
            ax.bar_label(bars,fontsize=8,padding=2)
        ax.set(xticks=x,xticklabels=['内外','同义表达','皮与肉','切开前可见性'],ylim=(0,38),ylabel='物体数')
    legend(f,axs)
    save(f,'behavior','按典型颜色计分。品种与成熟度可改变颜色，皮与肉的说法对坚果和荚果有歧义。')
    f,axs=panel('同义提问中，哪些方向跟着物体走？','在最后四个词位计算由外侧改问内侧产生的新增差。以开发对象各自问法的均值估计共享方向。')
    for ax,r in zip(axs,reports):
        d=[r['geometry'][str(k)+'_joint'][1] for k in [8,14,20]]
        for key,label,c in [('common','同义题与共享方向',blue),('raw','同物跨问法',green),('residual','扣均值后同物',rust),('control','扣均值后错物',gray)]:
            ax.plot([8,14,20],[j[key]for j in d],marker='o',label=label,color=c,lw=2.2)
        ax.set(xticks=[8,14,20],xlabel='完成的层数',ylabel='平均余弦',ylim=(-.25,1.04))
    legend(f,axs)
    save(f,'geometry','35 个异色物体。错物取其余 34 个物体的平均，物体信号也可能包含词形、长度和位置等信息。')
    f,axs=panel('相同投影和长度下，额外方向对答案影响多大？','参照为加回一半的真实新增差。两组都增加正交分量，使总长度回到真实差的长度。')
    for ax,r in zip(axs,reports):
        for j,(key,label,c)in enumerate([('random','三个随机方向',gray),('wrong','两个其他物体的方向',rust)]):
            values=np.array([r['dose'][str(k)][key]['mae']for k in [8,14,20]])
            y=values[:,0]
            bars=ax.bar(np.arange(3)+.18*(2*j-1),y,.34,label=label,color=c,yerr=[y-values[:,3],values[:,4]-y],capsize=3)
            ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
        ax.set(xticks=range(3),xticklabels=['hs[8]','hs[14]','hs[20]'],ylabel='竞争分差的平均绝对变化')
        ax.set_ylim(0,ax.get_ylim()[1]*1.17)
    legend(f,axs)
    save(f,'rotation','误差棒是按物体重抽的逐项 95% 区间。主检使用 hs[14] 配对差的 99.5% 区间。')
    f,axs=panel('固定 hs[20] 干预，能否从早期状态预测个体差异？','新物体与新问法同时留出。各问法和方向扣除共同变化后，正值表示优于组内均值。')
    for ax,r in zip(axs,reports):
        values=np.array([r['prediction']['novel']['20'][key]['r2']for key in ['0','8','14','20']])
        ax.imshow(values,cmap='RdBu',aspect='auto',vmin=-.5,vmax=.5)
        for (i,j),v in np.ndenumerate(values):
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white'if abs(v)>.31 else '#142e43',weight='bold')
        ax.set_xticks(range(4),['半量分差','随机变化','错物变化','共同替代缺口'])
        ax.set_yticks(range(4),['嵌入','hs[8]','hs[14]','hs[20]'])
    save(f,'prediction','留出组均值仅用于事后评价 R²。hs[20] 是干预入口的同期读数，未读取干预结果。色阶截于 ±0.5，格内显示原数。')
    f,axs=panel('其他物体的方向中，哪部分影响了颜色竞争？','hs[14] 探索性补测。相对半量状态，比较等长、等投影的四种正交分量。')
    for ax,tag,r in zip(axs,models,reports):
        d=read(B/f'{tag}_split.json')
        y=[r['dose']['14']['random']['mae'][0],*[d[k]['mae'][0]for k in ['equalA','equalB','both']]]
        bars=ax.bar(x,y,color=[gray,rust,green,blue],width=.62)
        ax.bar_label(bars,fmt='%.3f',padding=3)
        ax.set(xticks=x,xticklabels=['随机','反向本物残差','其他物体残差','两项联合'],ylabel='竞争分差平均绝对变化')
        ax.set_ylim(0,max(y)*1.24)
    save(f,'split','35 个物体，每个 8 题。联合作用按两项相加后的方向配平。各柱表示单独实验，不可直接相加。')
if __name__=='__main__':run()
