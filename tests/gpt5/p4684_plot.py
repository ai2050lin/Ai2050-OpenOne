"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4684_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4684_fonts'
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
def bars(ax,vals,labels,palette):
    x=np.arange(len(vals))
    z=np.array(vals)
    ax.axhline(0,color=gray,linewidth=.8)
    ax.bar(x,z[:,0],width=.66,color=palette,yerr=[z[:,0]-z[:,1],z[:,2]-z[:,0]],capsize=3,ecolor='#234057')
    ax.set_xticks(x,labels)
    ax.set_ylabel('平均目标色领先量（logit）')
def render():
    main=[read(B/f'{tag}_route.json')for tag in models]
    dose=[read(B/f'{tag}_dose.json')for tag in models]
    extra=[read(B/f'{tag}_extra.json')for tag in models]
    f,axs=panel('四处信息如何共同改变颜色答案？','每格为 512 问中互换材料后目标色的胜率。行选择末位和提问缓存，列选择材料和其余记录缓存。',5.45)
    cmap=LinearSegmentedColormap.from_list('scale',['#eef3f7','#9dd8d0','#00655f'])
    for ax,r in zip(axs,main):
        keys=[[f'{h}{a}{b}{q}' for a,b in [(0,0),(1,0),(0,1),(1,1)]]for h,q in [(0,0),(1,0),(0,1),(1,1)]]
        matrix=np.array([[r['arms'][k]['wins']/512 for k in row]for row in keys])
        ax.imshow(matrix,cmap=cmap,vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(4),['原记录','仅材料','其余记录','完整记录'])
        ax.set_yticks(range(4),['原问题','仅末位','仅提问缓存','末位＋提问'])
        ax.tick_params(length=0,pad=7)
        for (i,j),val in np.ndenumerate(matrix):
            ax.text(j,i,f'{val:.1%}',color='white'if val>.68 else '#16334b',ha='center',va='center',weight='bold')
    save(f,'cells','两模型共用 0–100% 色标。材料位置取两题材料跨度并集。右下为自然换料重放，左上为原题。')
    f,axs=panel('同样大的扰动，哪一种能改变答案？','每对材料仅用第一问法的 8 格。左三项和逐位对照按嵌入直通差等幅，右三项在删去新增差后做大剂量救援。')
    for ax,r in zip(axs,dose):
        bars(ax,[r['arms'][k]['m']for k in ['E','lowN','local','lowRandom','highE','rescue','highRandom']],
          ['直通差','新增差','新增差\n逐位配幅','随机\n符号','直通差','新增差','随机\n符号'],[blue,green,green,gray,blue,green,gray])
        ax.axvline(3.5,color=gray,linestyle='--',linewidth=1)
    save(f,'dose','误差线为 32 对材料整组重抽的逐项 95% 区间。正值表示目标色平均领先。高剂量直通差可能偏离自然状态。')
    f,axs=panel('单题嵌入能否预测换料后的行为？','预测器用嵌入复现寻找内容位置。柱高依次表示换料赢家、最高第三色和影响最大的一路的命中率。',5.45)
    for ax,r,e in zip(axs,main,extra):
        for offset,key,label,color in [(-1,'match','复现匹配',green),(0,'order','顺序',blue),(1,'shuffle','打乱',gray)]:
            arr=[r['prediction'][key][k][0]for k in ['winner','third','route']]
            ax.bar(np.arange(3)+offset*.23,arr,width=.215,label=label,color=color)
        ax.hlines(e['all']['baseline'][0],1.63,2.37,colors=rust,linewidth=2.5,label='开发集固定猜一路')
        ax.set(ylim=(0,1.05),xticks=[0,1,2],xticklabels=['赢家','第三色','影响最大的一路'])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.50,.073),ncol=4,frameon=False)
    save(f,'prediction','命中以模型真实计算为准。第三色从原色与目标色之外的九色中选择。固定猜按开发集最常见路径确定。')
    f,axs=panel('深层候选群对换料的响应能恢复多少？','按 P4682 预选群，在每层末位比较 128 个门控乘积变化。以自然换料为参照，计算相对零变化的平方误差降低率。',5.5)
    for ax,e in zip(axs,extra):
        for j,label,c in [(0,'仅末位',blue),(1,'末位＋记录',green),(2,'末位＋提问缓存',purple)]:
            for key,style in [('diff','-'),('same','--')]:
                ax.plot(range(28,36),np.array(e[key])[:,j],style,color=c,label=label if key=='diff'else None,lw=2)
        ax.set_xticks(range(28,36),[f'B{i}'for i in range(28,36)])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',alpha=.18)
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.50,.073),ncol=3,frameon=False)
    save(f,'groups','实线为异色材料，虚线为同色异物。比例衡量候选群的响应重建。重复选出的层内单元见 P4682 的单元表。')
if __name__=='__main__':render()
