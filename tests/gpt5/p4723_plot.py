"""Static, reproducible research figures; no client changes."""
from p4723_score import *
import os
check_write(R,1<<29)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4723')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#374959','text.color':'#193348','axes.titleweight':'bold','figure.dpi':140})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#14747c','#b85427','#5f5091','#56789a','#9d4467']
def finish(fig,axes,label,title,path,bottom=.25):
    fig.suptitle(title,fontsize=14,fontweight='bold')
    axes[0].set_ylabel(label)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=len(l),loc='lower center',frameon=False,fontsize=10)
    fig.subplots_adjust(top=.77,bottom=bottom,left=.085,right=.98,wspace=.13)
    fig.savefig(R/path,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def plot():
    fig,axes=plt.subplots(1,3,figsize=(11.7,4),sharey=True)
    for ax,tag,title in zip(axes,MODELS,names):
        y=np.array(read(R/tag/'results.json')['depth']['z']['avg'])
        D=len(y);x=np.arange(-10,0)
        ax.axvspan(-4.18,-3.82,color='#e9dfbf',alpha=.7)
        for j,label in enumerate(['冒号结尾','is 结尾']):
            a=y[-10:,j]
            ax.plot(x,a,color=pal[j],label=label,marker='o' if not j else 's',markersize=4)
            ax.scatter(x[a.argmin()],a.min(),s=85,edgecolor=pal[j],facecolor='none',lw=1.5,zorder=3)
        ax.set_title(title,fontsize=12)
        ax.set_xticks([-10,-8,-6,-4,-2,-1])
        ax.set_xlabel(f'相对块号（−4 对应 B{D-4}）')
        ax.grid(axis='y',alpha=.25)
    finish(fig,axes,'同属物种差跨属性余弦','门控乘积的最后十块  /  136 个新属，空圈标出窗口内最低点','depth.png')
    fig,axes=plt.subplots(1,3,figsize=(11.7,4),sharey=True)
    for ax,tag,title in zip(axes,MODELS,names):
        r=read(R/tag/'results.json')
        D=describe(tag)['blocks']
        for j,(k,w) in enumerate(zip(['attention_direct','attention_recompute','product','gate','up'],['仅注意力写入','注意力后重算','门控乘积','仅 Gate','仅 Up'])):
            y=[r['B'+str(i)][k]['energy']*100 for i in [D-4,D-1]]
            ax.bar(np.arange(2)+.16*(j-2),y,.15,label=w,color=pal[j])
        ax.set_title(title,fontsize=12);ax.grid(axis='y',alpha=.2);ax.set_xticks([0,1],[f'B{D-4}',f'B{D-1}'])
    finish(fig,axes,'相对平方变化 × 100','分支消差后，两物种分差改变多少？  /  各柱是独立干预，不能相加','branches.png',.18)
    fig,axes=plt.subplots(1,3,figsize=(11.7,4),sharey=True)
    for ax,tag,title in zip(axes,MODELS,names):
        y=np.array(read(R/tag/'results.json')['gain']['mean'])*100
        for j,(i,label) in enumerate(zip([2,3,4,5,6],['固定一半','按属性固定','词嵌入','hs[8]','hs[14]'])):
            ax.bar(j,y[i],.73,label=label,color=pal[j])
            ax.annotate(f'{y[i]:.2f}',(j,y[i]),xytext=(0,4 if y[i]>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(0,c='#96a4ab',lw=.7);ax.set_xticks([]);ax.set_title(title)
        ax.grid(axis='y',alpha=.2);ax.margins(y=.22)
    finish(fig,axes,'原始响应恢复率 %','提前确定剂量后的真实干预  /  12 个跨属性方向、两种结尾等权','gain.png',.18)
if __name__=='__main__':plot()
