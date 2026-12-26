from p4663_panel import B,read,ROOT,check_write
import os
check_write(B,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4663_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
reports=[read(B/(m+'_report.json'))for m in ['qwen','glm']]
titles=['Qwen3-14B','GLM4-9B']
ink='#19354a'
colors=['#06695f','#8f49a0']
cmap=LinearSegmentedColormap.from_list('reuse',['#9d422c','#fdf1e5','#f6f8fa','#9ddfd1','#005558'])
def annotate(fig,title,sub):
    fig.text(.035,.943,title,fontsize=18,weight='bold',color=ink)
    fig.text(.035,.894,sub,color='#40586b')
def atlas():
    fig,axes=plt.subplots(2,1,figsize=(12.8,9))
    fig.subplots_adjust(left=.16,right=.975,top=.823,bottom=.135,hspace=.42)
    annotate(fig,'同色条件下的类别相似性，从物名到问尾','P4663   /   新问法 Its usual color is   /   19 对物体，平均中英文名   /   每列对应一个 Transformer 块')
    rows=[('state',0,'物名 · 输入状态'),('qk',0,'物名 · 角色分配'),('att',0,'物名 · 注意力写入'),
          ('product',0,'物名 · Gate × Up'),('total',0,'物名 · 总写入'),
          ('qk',1,'问尾 · 角色分配'),('head',1,'问尾 · O 投影前'),('att',1,'问尾 · 注意力写入'),
          ('gate',1,'问尾 · SiLU 门'),('up',1,'问尾 · Up'),
          ('product',1,'问尾 · Gate × Up'),('mlp',1,'问尾 · MLP 写入'),('total',1,'问尾 · 总写入')]
    for ax,report,title in zip(axes,reports,titles):
        data=np.array([np.array(report['atlas'][key+'_center'])[:20,pos][:,[2,5]].mean(1) for key,pos,_ in rows])
        im=ax.imshow(data,vmin=-.43,vmax=.43,cmap=cmap,aspect='auto')
        for (r,c),v in np.ndenumerate(data):
            ax.text(c,r,f'{v:.2f}' if abs(v)>.00499 else '0',ha='center',va='center',fontsize=8.5,color='white' if abs(v)>.33 else ink)
        ax.set_title(title,loc='left',fontweight='bold',color=ink)
        ax.axhline(4.5,color='white',lw=2)
        ax.set_yticks(range(len(rows)),[r[-1] for r in rows],fontsize=10)
        ax.set_xticks(range(20),[f'B{i}'for i in range(20)],fontsize=9)
        ax.tick_params(length=0,pad=5)
        for sp in ax.spines.values():sp.set_visible(False)
    cb=fig.colorbar(im,cax=fig.add_axes([.16,.066,.35,.015]),orientation='horizontal',extend='both')
    cb.outline.set_visible(False)
    fig.text(.555,.064,'同类搭档减跨类参照的中心化余弦差，正值表示同类更近',color=ink)
    fig.text(.036,.012,'物名取整名均值，问尾取末位。角色分配按每头到前缀、物名、问句的注意力份额计。各行单独计算相似性，不可相加。',fontsize=10,color=ink)
    fig.savefig(B/'atlas.png',dpi=150)
    plt.close(fig)

def causal():
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.6))
    fig.subplots_adjust(left=.18,right=.965,top=.755,bottom=.165,wspace=.21)
    annotate(fig,'同类供体能保留多少原计算？','横轴为跨类同色供体的误差减同类同色供体的误差。正值表示同类更接近原计算。')
    keys=[f'B{k}_other_{m}-B{k}_same_{m}'for k in [0,8,13]for m in ['K','V','KV']]+['other-same','gateOther-gateSame','upOther-upSame']
    labels=[k+'  '+m for k in ['B0–7','B8–12','B13']for m in ['K','V','K+V']]+['B13  头与单元','B13  Gate 换源','B13  Up 换源']
    for i,(ax,metric,title) in enumerate(zip(axes,['write','margin'],['B13 写入相对误差差值','十条竞争分差 RMS 误差差值'])):
        ax.axvline(0,color='#73899b',lw=1)
        for j,(r,color) in enumerate(zip(reports,colors)):
            x,l,h=np.array([r['usual']['contrasts'][k][metric]['all'] for k in keys]).T
            ax.errorbar(x,np.arange(len(x))+.13*(2*j-1),xerr=[x-l,h-x],fmt=['o','s'][j],color=color,ms=5,lw=1.5,capsize=2,label=titles[j])
        ax.set_yticks(range(len(keys)),labels if i==0 else ['']*len(keys))
        ax.set_ylim(len(keys)-.55,-.55)
        ax.set_title(title,loc='left',color=ink,fontweight='bold',pad=12)
        ax.tick_params(length=0,pad=6)
        for y in [2.5,5.5,8.5]:ax.axhline(y,color='#c1cfd7',lw=.8)
        for sp in ax.spines.values():sp.set_visible(False)
    axes[0].legend(loc='lower left',bbox_to_anchor=(-.04,1.10),ncol=2,frameon=False)
    fig.text(.036,.048,'新问法  /  19 对，18 细类重抽 5,000 次，线段为描述性 95% 区间。参照有重复，各项未校正多重比较。',fontsize=10,color=ink)
    fig.savefig(B/'causal.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':
    atlas()
    causal()
