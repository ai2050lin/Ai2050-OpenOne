"""Local static measurements. H entries are forward contributions, not individual causal conclusions."""
from p4733_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4733')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
pal=['#08776f','#b85621','#435aa4','#859aad']
def apple():
    d=read(R/'qwen_results.json')
    a=d['example'][1]['margins']
    b=d['example'][3]['margins']
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    for ax,names,labels,title in [(axs[0],['cut'+str(k) for k in (0,1,2,4,3,5,6,7)],['自然','关 9998','关 7339','关 15287','关前两者','关首末两者','关后两者','三者全关'],'三单元八种开关组合'),(axs[1],['cut7','35M','36M','37M','38M','39M','mlp_locked','att_locked'],['三者全关','钳回 B35 MLP','钳回 B36 MLP','钳回 B37 MLP','钳回 B38 MLP','钳回 B39 MLP','连续钳回 MLP','连续钳回注意力'],'三关后，恢复下游原有写入')]:
        y=np.arange(len(labels))
        ax.set_title(title,fontsize=11,pad=12)
        for offset,v,col,label in [(-.16,a,pal[0],'flesh'),(.16,b,pal[1],'edible interior')]:
            x=[v[k][2]for k in names]
            ax.barh(y+offset,x,.28,color=col,label=label)
            for i,val in enumerate(x):ax.text(val+(.1 if val>=0 else -.1),i+offset,f'{val:+.2f}',ha='left' if val>=0 else 'right',va='center',fontsize=8,color=col)
        ax.set_yticks(y,labels,fontsize=9);ax.invert_yaxis();ax.margins(x=.23,y=.05);ax.axvline(0,color='#314450',lw=.8);ax.tick_params(axis='x',labelsize=8)
    fig.text(.035,.925,'青苹果果肉   /   最终白减绿分差',fontsize=14,weight='bold')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.96,.98),frameon=False,ncol=2)
    fig.text(.035,.035,'Qwen3-14B  ·  正值偏白，负值偏绿。分差不代表两者必居首位。单次钳回是把该块对应写入换成自然值。',fontsize=9)
    fig.subplots_adjust(left=.107,right=.98,top=.8,bottom=.15,wspace=.45)
    fig.savefig(R/'apple.png');plt.close(fig)
def heads():
    d=np.load(R/'qwen/routes.npz')
    fig,axs=plt.subplots(1,2,figsize=(10,5.3))
    for i,ax in enumerate(axs):
        loc=256+1057
        v=d['H'][:,loc,:,i*3]/d['rms'][0,1057,0]
        m=np.abs(v).max()
        image=ax.imshow(v,cmap='RdBu_r',vmin=-m,vmax=m,aspect='auto',interpolation='nearest')
        k=np.arange(14,len(v))
        ax.scatter(d['chosen'][14:,0],k,edgecolor='#182633',facecolor='none',s=23,lw=.85)
        ax.set_title(['Gate 预激活','Up 预激活'][i],fontsize=11)
        ax.set_xlabel('注意力头（从 0 数）',fontsize=9)
        ax.set_ylabel('块 B',fontsize=9);ax.tick_params(labelsize=8)
        fig.colorbar(image,ax=ax,shrink=.85,pad=.03).ax.tick_params(labelsize=8)
    fig.subplots_adjust(top=.82,bottom=.18,left=.075,right=.99,wspace=.22)
    fig.text(.04,.917,'青苹果 flesh   /   各注意力头写入对 B34 单元 9998 的直接投影',fontsize=13,weight='bold')
    fig.text(.04,.045,'红正蓝负，色标分开。圆圈标记训练集选出的联合阻断头。仅计末位头写入，未含嵌入和 MLP。颜色本身不作因果判决。',fontsize=9)
    fig.savefig(R/'heads.png');plt.close(fig)
def panel():
    fig,axs=plt.subplots(1,3,figsize=(10.5,4))
    for tag,ax in zip(MODELS,axs):
        d=read(R/f'{tag}_results.json')['primary']
        for i,(name,stat)in enumerate(d.items()):
            x,lo,hi=stat
            ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],color=pal[0]if lo>0 else pal[1]if hi<0 else pal[2],fmt='o',capsize=3)
        ax.set_title(tag,fontsize=11)
        ax.set_yticks(range(4),['选头阻断','三元救援','跨名余项','预测回填'],fontsize=9)
        ax.set_ylim(3.6,-.6);ax.axvline(0,lw=1,color='#546a7b');ax.tick_params(axis='x',labelsize=8)
    fig.subplots_adjust(top=.78,bottom=.2,wspace=.55,left=.1,right=.99)
    fig.text(.035,.91,'200 属同色配对   /   四项预设检验的平均误差差值',fontsize=14,weight='bold')
    fig.text(.035,.043,'正值有利于候选。横线为校正区间，横轴分开。蓝色跨零，绿色支持，棕色反向。此处含原答错误的题，只衡量响应。',fontsize=9)
    fig.savefig(R/'tests.png');plt.close(fig)
def polarity():
    d=R/'qwen'
    z=np.load(d/'routes.npz')['prod'][0,:,:3]
    t=np.load(d/'scores.npz')['logits'].astype(float)
    fig,axs=plt.subplots(1,3,figsize=(11.4,4.3))
    for j,(ax,elt,n) in enumerate(zip(axs,(9,10,6),('9998 · 白','7339 · 黄','15287 · 粉'))):
        x=t[1<<j]-t[0]
        y=x[:,elt]-np.delete(x,elt,1).mean(1)
        ax.axhline(0,lw=.8,color='#607287')
        ax.axvline(0,lw=.8,color='#607287')
        for label,sl,c in [('花色',slice(0,800),pal[0]),('食物部位',slice(800,1056),pal[1])]:
            ax.scatter(z[sl,j],y[sl],s=8,alpha=.55,color=c,label=label,linewidths=0)
        ax.set_title(n,fontsize=11)
        ax.set_xlabel('自然激活  SiLU(Gate) × Up',fontsize=9)
        ax.tick_params(labelsize=8)
    axs[0].set_ylabel('关闭单元后的对应色相对分差变化',fontsize=9)
    fig.text(.04,.915,'Qwen B34   /   同一单元的作用可以反向',fontsize=14,weight='bold')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.99),frameon=False,ncol=2)
    fig.text(.04,.027,'每点一题，非独立重复。纵轴为该色减另十色均值的变化。使用实测深层激活，非提前预测。颜色取 P4732 静态输出列最低项。',fontsize=9)
    fig.subplots_adjust(left=.078,right=.98,top=.8,bottom=.20,wspace=.25)
    fig.savefig(R/'polarity.png');plt.close(fig)
if __name__=='__main__':
    polarity()
    apple();heads()
    if (R/'llama_results.json').exists():panel()
