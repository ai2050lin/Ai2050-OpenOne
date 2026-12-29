"""Static local figure. Native atlas, descriptive measurements and controlled effects."""
from p4752_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4752')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})

from matplotlib.colors import LogNorm
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
tags=['颜色','形状','质地','类别']
def prep(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',alpha=.26);ax.tick_params(length=0)
def summary():
    f,axes=plt.subplots(2,3,figsize=(12,6.6))
    f.subplots_adjust(left=.082,right=.96,wspace=.24,hspace=.48,top=.79,bottom=.15)
    f.text(.033,.932,'P4752   /   同一个词在不同位置可读出什么？',fontsize=17,weight='bold')
    for i,(c,lab)in enumerate(zip(['#087e80','#234b95','#c46728'],['物名','属性词','末位'])):
        f.text(.04+.095*i,.875,'●  '+lab,color=c)
    f.text(.36,.875,'上排为 32 类检索率（%）     下排为两套提示产生的词义差向量余弦',fontsize=10)
    for i,k in enumerate(MODELS):
        g=read(R/(k+'_geometry.json'))['coords'];d=read(R/k/'audit.json')['points']
        a,b=axes[:,i];prep(a);prep(b);a.set_title(names[i],pad=9)
        for kind,c in zip(['name','question','last'],['#087e80','#234b95','#c46728']):
            a.plot(d,[100*g[kind+str(j)][0]for j in d],'o-',lw=2,ms=4,c=c)
        a.axhline(100/32,ls=':',color='#62717b');a.set_ylim(-2,103)
        for kind,c in [('name','#087e80'),('last','#c46728')]:
            for col,style in [(9,'-'),(6,'--')]:
                b.plot(d,[g[kind+str(j)][col]for j in d],style,marker='o'if col==9 else 's',ms=3.5,lw=1.8,color=c)
        b.set_ylim(-.12,.9);b.axhline(0,c='#707778',lw=.6)
        for ax in (a,b):ax.set_xticks(d);ax.tick_params(labelsize=9)
        b.set_xlabel('状态深度 hs')
    f.text(.04,.05,'实线为提示在前，虚线为提示在后。下排只取提示等长的 30 个留出词。后置提示在物名处没有可见差异，零向量按 0 绘制。',fontsize=9.5)
    f.savefig(R/'paths.png');plt.close(f)
def maps():
    cats=[r['cl']for r in read(R/'rows.json')[:4096:128]]
    for i,k in enumerate(MODELS):
        d=R/k;D=read(d/'audit.json')['points'][-1];m=np.load(d/'geometry.npz')
        f,aa=plt.subplots(2,2,figsize=(12,12));f.subplots_adjust(top=.89,left=.09,bottom=.105,right=.97,hspace=.38,wspace=.22)
        f.suptitle(names[i]+'    /    32 类词在四个位置的相对关系',fontsize=16,y=.975)
        f.text(.18,.933,'行是留出词的类别，列是发现集的类别中心。颜色表示与该中心的平均余弦。两个集合使用不同问法。',fontsize=10)
        for ax,key,label in zip(aa.ravel(),['name0','name8','question14','mlp'+str(D-4)],['物名嵌入','物名 hs[8]','属性词 hs[14]',f'末位 B{D-4} 门控乘积']):
            im=ax.imshow(m[key],aspect='auto',vmin=-.6,vmax=.6,cmap='RdBu_r',interpolation='nearest')
            ax.set_title(label);ax.set_xticks(range(32),cats,rotation=90,fontsize=7);ax.set_yticks(range(32),cats,fontsize=7);ax.tick_params(length=0)
        f.colorbar(im,cax=f.add_axes([.28,.024,.44,.011]),orientation='horizontal',extend='both')
        f.savefig(d/'classes.png');plt.close(f)
        a=np.load(d/'profiles.npz')['attrHold']
        f,aa=plt.subplots(2,2,figsize=(10.8,8.4))
        f.subplots_adjust(left=.08,right=.96,top=.855,bottom=.15,hspace=.32,wspace=.26)
        f.suptitle(names[i]+'    /    逐头读取物名的变化',y=.975,fontsize=16)
        f.text(.08,.914,'同一物体换问题，各头末位对物名的注意力质量减四问平均，按 256 个留出词求均值。阅读权重仅供定位。')
        for ax,j in zip(aa.ravel(),range(4)):
            im=ax.imshow(a[:,j]*100,aspect='auto',vmin=-10,vmax=10,cmap='RdBu_r',interpolation='nearest')
            ax.set_title(tags[j]);ax.set_ylabel('层 B');ax.set_xticks(np.arange(0,a.shape[2],4));ax.set_yticks(np.arange(0,D,4))
        f.colorbar(im,cax=f.add_axes([.29,.064,.42,.015]),orientation='horizontal',extend='both')
        f.text(.075,.049,'横轴为头编号 H',fontsize=9);f.text(.77,.049,'单位为百分点',fontsize=9)
        f.savefig(d/'routes.png');plt.close(f)
    f,aa=plt.subplots(1,3,figsize=(12,4.2));f.subplots_adjust(left=.065,right=.97,top=.73,bottom=.275,wspace=.24)
    f.text(.038,.9,'末位神经元群消融对下一词分布的影响',fontsize=16,weight='bold')
    f.text(.04,.813,'行是问题，列是消融的单元群。最后一列为按实际写入幅度配平的活跃对照。数值越大，原模型的输出分布变化越大。',fontsize=10)
    for i,k in enumerate(MODELS):
        ax=aa[i];a=np.array(read(R/(k+'_scores.json'))['hold1']['matrix'])[:,[1,2,3,4,7]]*1000
        im=ax.imshow(a,cmap='Blues',norm=LogNorm(.01,100),aspect='auto')
        ax.set_title(names[i]);ax.set_xticks(range(5),tags+['等幅']);ax.set_yticks(range(4),tags);ax.tick_params(length=0,pad=6)
        for (u,v),val in np.ndenumerate(a):
            ax.text(v,u,f'{val:.2f}' if val>=.01 else '<.01',ha='center',va='center',fontsize=8,color='white' if val>3 else '#132a38')
    f.colorbar(im,cax=f.add_axes([.32,.11,.36,.022]),orientation='horizontal',extend='both')
    f.text(.04,.08,'KL × 1000，对数色阶',fontsize=9)
    f.savefig(R/'groups.png');plt.close(f)
if __name__=='__main__':summary();maps()
