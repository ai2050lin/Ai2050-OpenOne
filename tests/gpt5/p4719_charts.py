"""Offline, publication-style interval plots. No client code."""
from p4719_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4719_fonts'
check_write(fontdir,4<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#b4c2cb','xtick.color':'#435d72',
    'ytick.color':'#1c3852','text.color':'#173148','axes.titleweight':'bold','axes.unicode_minus':False})
teal,blue,rust,muted,violet='#00766b','#306b9f','#ad431f','#6a8191','#7147a3'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def figure(stem,title,note,cats,labels,values,foot,series,unit=100,cols=None):
    n=len(labels);height=2.03+n*.73
    fig,axes=plt.subplots(1,3,figsize=(13.0,height),sharey=True)
    fig.subplots_adjust(left=.136,right=.96,top=1-1.50/height,bottom=.60/height,wspace=.17)
    fig.text(.022,1-.31/height,title,weight='bold',fontsize=15)
    fig.text(.022,1-.63/height,note,color='#425e73',fontsize=10)
    fig.text(.022,.18/height,foot,color='#425e73',fontsize=9.5)
    colors0=cols or [teal,blue,rust]
    for j,k in enumerate(cats):
        fig.text(.022+.216*j,1-.94/height,'●  '+k,color=colors0[j],fontsize=10,weight='bold')
    data=unit*np.array(values)
    a=min(0,data.min());b=max(0,data.max());width=b-a
    for i,ax in enumerate(axes):
        ax.set_title(names[i],fontsize=11,pad=7)
        ax.set_yticks(np.arange(n),labels);ax.tick_params(axis='y',length=0,pad=7)
        ax.set_ylim(n-.5,-.5);ax.axvline(0,lw=.9,color='#8ba2b2')
        ax.set_xlim(a-.05*width,b+.34*width)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',alpha=.15);ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
        for h in range(n):
            if h%2==0:ax.axhspan(h-.48,h+.48,color='#f3f7f9',zorder=-1)
            for j,(avg,lo,hi) in enumerate(data[i,h]):
                y=h+(j-(len(cats)-1)*.5)*(.32 if len(cats)<3 else .265)
                color=colors0[j];ax.plot([lo,hi],[y,y],color=color,lw=1.9)
                ax.scatter([avg],[y],s=26,color=color,zorder=4)
                digits=2 if stem=="forecast" or unit!=100 else 1
                ax.text(hi+.04*width,y,f'{avg:.{digits}f}'+series,fontsize=9,va='center',color=color)
    fig.savefig(R/(stem+'.png'),dpi=148);plt.close(fig)


def curves(S):
    fig,axes=plt.subplots(2,3,figsize=(13.6,7.2),sharey=True)
    fig.subplots_adjust(left=.077,right=.98,top=.78,bottom=.125,wspace=.11,hspace=.28)
    fig.text(.024,.935,'切换提问方式时，同一干预的响应方向如何逐层改变？',weight='bold',fontsize=15)
    fig.text(.024,.88,'同前文，字母指代改问物名。每层比较两种语境的末位响应余弦，1 表示方向一致。圆点为独立计算的十一色输出余弦。',fontsize=10)
    fig.text(.024,.045,'阴影区为 B14–25 干预窗口。B26 起提示缓存取接收者中点，末位自由更新。浅色带为接收者重抽区间。',fontsize=9)
    for t,m in enumerate(['原路分配','使用 Q 路分配','原路倒序']):
        fig.text(.025+.225*t,.825,'●  '+m,color=[teal,blue,rust][t],weight='bold')
    for i,k in enumerate(['V','K']):
        for j,a in enumerate(S):
            ax=axes[i,j]
            if i==0:ax.set_title(names[j],fontsize=11)
            if not j:ax.set_ylabel(k+' 路响应余弦')
            ax.axvspan(14,25,color='#e8eef4');ax.set_ylim(-.35,1.045);ax.grid(axis='y',alpha=.15);ax.axhline(0,color=muted,lw=.8)
            for p,(l,color) in enumerate(zip([1-i,2,3],[teal,blue,rust])):
                v=a['angle'][k][l][0]
                y=np.array(v['depth']);x=np.arange(len(y))+14
                ax.plot(x,y[:,0],lw=1.6,ls=['-','--',':'][p],color=color)
                ax.fill_between(x,y[:,1],y[:,2],color=color,alpha=.07)
                ax.scatter(x[-1]+1.5+p*.65,v['output'][0],color=color,s=22)
            ax.set_xticks([14,19,25,x[-1],x[-1]+2.2],['B14','19','25',str(x[-1]),'输出'])
    fig.savefig(R/'depth.png',dpi=148);plt.close(fig)
def allocation():
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.4),sharey=True)
    fig.subplots_adjust(left=.06,right=.98,top=.74,bottom=.20,wspace=.14)
    fig.text(.02,.91,'同样的总幅度，分配到哪些层？',weight='bold',fontsize=15)
    fig.text(.02,.82,'以 V 路为例。每个供体先归一化，逐层取平方后对四个供体平均。每条曲线跨层之和为 100%。',fontsize=10)
    for i,tag in enumerate(MODELS):
        ax=axs[i];ax.set_title(names[i]);ax.grid(axis='y',alpha=.17)
        with np.load(R/'cross'/tag[0]/'test.npz')as z:a=(z['amp']/z['total'])**2
        for v,n,c,l in zip([a[1],a[2],a[0],a[1,::-1]],['原 V','换 Q','换 K','V 倒序'],[teal,blue,violet,rust],['-','--','-.',':']):
            ax.plot(np.arange(14,26),v.mean(1)*100,l,color=c,label=n,lw=2)
        ax.set_xticks([14,16,18,20,22,24,25]);ax.set_ylim(bottom=0)
    axs[0].set_ylabel('每层占比（%）')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.savefig(R/'allocation.png',dpi=148);plt.close(fig)
if __name__=='__main__':
    check_write(R,1<<26)
    S=[read(R/f'{k}_score.json')for k in MODELS]
    curves(S);allocation()
    figure('profiles','在相同的总长度下，改变层间分配会怎样？','固定 V 的逐层方向。相对原 V 曲线，比较十一色响应向量的误差范数。值越高，变化越大。',['字母指代','保留前文直问物名','完全去字母'],['换 K 曲线','换 Q 曲线','原曲线倒序','半步外推'],[[[b[k]['double'if k=='small'else 'error']for b in s['routes']['V']]for k in ['K','Q','reverse','small']]for s in S],'误差除以原响应范数。每模型 80 对接收者、双序、4 个固定供体。区间按接收者对重抽。','%')
    figure('alias','同物异名能否比同科同花色错物更接近？','每个供体使用同一接收者群。正差值有利于同物，横线为接收者对与物种对同时重抽的 98.33% 区间。',['输出方向余弦或余弦差'],['真别名','同科错物','配对差值','排除蔷薇科后差值'],[[[s['match'][k]]for k in ['true','wrong','diff','other']]for s in S],'28 对物种，10 个科。误差区间不覆盖未见科。数值反映干预响应的相似性。','',1)
    T=[read(R/'replication'/f'{k}_score.json')for k in MODELS]
    figure('forecast','修正后的独立验证 · 15 对新物种的 V 方向预报','以预测和实测的十一色响应向量夹角余弦衡量方向。错配保留接收者，只在同科同色的物种对中交换供体。',['学名','俗名'],['词嵌入','hs[8]','hs[14]','同色错配','去接收差异'],[[[s['pred'][k][m]['direction'] for k in ['latin','alias']]for m in ['embed','h8','h14','swap','noReceiver']]for s in T],'训练仅用 P4717 旧句干预数据。区间为双向重抽 98.33% 区间。方向和强度分别验收。','',1,[teal,rust])
    figure('transfer','真别名优势是否在新物种中重现？','真别名减同科同花色错物。数值为十一色响应余弦的差，虚无基准为零。',['首批 28 对','复核 15 对'],['全部物种','排除蔷薇科','去目录花色方向'],[[[s['match'][k] if k!='projected' else read(base/f'{tag}_specificity.json')[k]['diff'] for s,base in [(S[j],R),(T[j],R/'replication')]] for k in ['diff','other','projected']] for j,tag in enumerate(MODELS)],'三模型使用相同材料。去目录花色方向为探索性对照，不能单独证明物种身份。','',1,[blue,teal])
