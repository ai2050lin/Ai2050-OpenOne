from p4665_plan import *
import os
check_write(B,1<<27)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4665_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
ink='#133047'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink,'axes.titleweight':'bold'})
tags=['qwen','glm']
names=['Qwen3-14B','GLM4-9B']
C=['#047f7a','#43619a','#d87f3d']
rep=[read(B/(tag+'_report.json'))for tag in tags]
def figure(title,note):
    f,axs=plt.subplots(1,2,figsize=(11.9,4.9))
    f.subplots_adjust(left=.08,right=.97,bottom=.25,top=.72,wspace=.21)
    f.text(.036,.92,title,weight='bold',size=17)
    f.text(.036,.844,note,color='#476475')
    for i,ax in enumerate(axs):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='y',lw=.65,color='#dde6e8')
        ax.set_axisbelow(True)
        ax.set_title(names[i],loc='left',size=12,pad=11)
    return f,axs
def save(f,note,path):
    f.text(.04,.048,note,color='#456376',size=10)
    f.savefig(B/(path+'.png'),dpi=121,bbox_inches='tight',pad_inches=.22)
    plt.close(f)
def bars(ax,x,y,colors,width,format='%.2f'):
    rects=ax.bar(x,y,width,color=colors)
    ax.bar_label(rects,fmt=format,fontsize=9,padding=3)
    return rects[0]
def roles():
    f,axs=figure('只改变位置编码，属性词的作用会怎样变化？','保持文本不变。在属性词前加间隔时，属性词与 is 一起后移一格。在属性词后加间隔时，仅 is 后移一格。')
    for ax,r in zip(axs,rep):
        x=np.arange(3)
        y=np.array(r['frames']['rate'])*100
        b=[bars(ax,x+(j-.5)*.34,y[k:k+3],C[j],.31,'%.1f')for j,k in enumerate([2,5])]
        ax.set_ylim(min(0,y[2:8].min()-4),max(43,y[2:8].max()*1.45))
        ax.set_xticks(x,['原始位置','属性词前加间隔','属性词后加间隔'])
        ax.legend(b,['color','hue'],loc='upper right',ncol=2,frameon=False)
    save(f,'纵轴为恢复 hs[14] 属性词后消除的十边际误差比例（%）。各条件的初始扰动不同，绝对增益与区间见报告。','position')
    f,axs=figure('浅层能否预测新的位置交互？','目标和参照均与训练分开。预测完整物名、属性词和末词之间的三组有符号交互。正值表示优于零预测。')
    for ax,r in zip(axs,rep):
        methods=['surface','embed','hs4','hs8','joint']
        x=np.arange(5)
        vals=np.array([[r['forecast']['1'][str(j)][m]['R'][0]*100 for m in methods] for j in [0,8]])
        b=[bars(ax,x+(j-.5)*.41,y,C[j],.39,'%.1f')for j,y in enumerate(vals)]
        ax.axhline(0,c=ink,lw=.9)
        ax.set_ylim(min(0,vals.min())*1.23-1,max(0,vals.max())+max(4,np.ptp(vals)*.44))
        ax.set_xticks(x,['词形','嵌入','hs[4]','hs[8]','三层联合'])
        ax.legend(b,['usual','未训练的 normal'],loc='upper right',ncol=2,frameon=False,fontsize=10)
    save(f,'纵轴为相对恒零预测的平方误差下降（%）。各类单独留出；分数为负表示预测比直接报零更差。','predict')
def identity():
    f,axs=figure('把西兰花换成 broccoli，和换成 asparagus 有何不同？','57 个物体，双向换语言。图示全组平均漂移，越低越接近天然状态。每个参照都与目标同色、等长且没有共同词片。')
    for tag,ax,r in zip(tags,axs,rep):
        E=read(B/(tag+'_equal.json'))
        x=np.arange(3)
        a=[r['error'][m][0]for m in ['alias','peerX','farX']]
        b=[z[0]for z in E['effect'][:3]]
        rect=[bars(ax,x+(j-.5)*.37,y,C[j],.34,'%.3f')for j,y in enumerate([a,b])]
        bars(ax,[3],[E['effect'][3][0]],C[2],.37,'%.3f')
        ax.set_ylim(0,max(a+b)*1.52)
        ax.set_xticks([0,1,2,3],['同物异名','同类他物','跨类他物','等幅打乱'])
        ax.legend(rect,['原始 V 替换','逐词片等幅'],ncol=2,loc='upper left',frameon=False)
    save(f,'各块逐物名词片配平 V 改变量。橙色为打乱异名差向量通道的对照。十边际漂移 RMS 小，也可能源于下游对该方向不敏感。','identity')
    f,axs=figure('物名的相对关系怎样从嵌入传到浅层？','同一目标分别与另一语言的自身名称、同类他物、跨类他物比较。每个物名先取全词片均值，再计算余弦。')
    for ax,r in zip(axs,rep):
        for j,m in enumerate(['同物异名','同类他物','跨类他物']):
            y=[r['geometry'][k]['cos'][j]for k in ['0','4','8']]
            ax.plot(range(3),y,'o-',color=C[j],label=m,lw=2.5)
            ax.text(2.07,y[-1],f'{y[-1]:.3f}',va='center',size=10,color=C[j])
        ax.set_xticks(range(3),['词嵌入','hs[4]','hs[8]'])
        ax.set_xlim(-.1,2.45)
        ax.set_ylim(0,1.03)
        ax.legend(loc='upper left',frameon=False,fontsize=10,ncol=3)
    save(f,'公共背景也会抬高余弦。更有意义的是同物与同类他物的差距。主图为观测关系，因果验证另见等幅替换图。','geometry')
if __name__=='__main__':roles();identity()
