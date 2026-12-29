"""Offline, publication-style interval plots. No client code."""
from p4716_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4716_fonts'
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

def plot16():
    scores,beh,prof=[[read(R/f'{tag}_{a}.json')for tag in MODELS] for a in ('score','behavior','profile')]
    figure('order','“第一个”会受字母排列影响吗？','同一对物体按两种顺序轮换。比较字母倒排时，按序数选物和按字母选物的命中率各下降多少。',['按序数选物的降幅','按字母选物的降幅','两种降幅之差'],['X/Y','A/B'],
      [[[a[k]['ordinalDrop'],a[k]['letterDrop'],a[k]['did']]for k in ('XYOrder','ABOrder')]for a in beh],
      '单位为百分点。正值表示字母顺排时更准确，线段为按物体对重抽的 98.33% 区间。仅计单问稳定异色组。','')
    figure('forecast','新物体、新供体、新句式上的个体预测','预测文件封存后执行正负 0.25 步的干预。扣除每种操作与排列各自的平均响应，比较未见物体上的误差降幅。',['嵌入','hs[8]','hs[14]'],['方向','增益','曲率'],
      [[[a['forecast'][k][1]['methods'][m]for m in ('e0','h8','h14')]for k in tasks[:3]]for a in scores],
      'R = 1 − SSE / SST。负值表示不如去均值后的零预测。每模型 80 对物体，按物体对重抽 4,000 次，线段为 98.33% 区间。','%')
    figure('rescue','固定操作与错误配对的救援对照','目标为同一接收者自身的正负 0.25 步响应。错排操作只交换供体声明中的两个字母，再逐路等幅配平。',['相对中点降低的误差'],['同排','错排','错排再反向','等幅乱序'],
      [[[a['rescue'][k]['raw']]for k in ('match','wrong','reverseWrong','noise')]for a in scores],
      '所有操作都经过接收者自己的后续层。负值表示偏离自身响应。线段为 98.33% 区间。','%')
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    fig.subplots_adjust(left=.067,right=.98,top=.69,bottom=.18,wspace=.21)
    fig.text(.02,.906,'给面粉和碳施加源自胡萝卜和羊毛的同一操作',fontsize=16,weight='bold')
    fig.text(.02,.825,'纵轴为白色减黑色的候选分差。两条曲线只交换接收者中的物体位置，提示字母仍按 X、Y 排列。各模型纵轴独立。')
    fig.text(.02,.746,'●  X 面粉，Y 碳',color=teal,weight='bold')
    fig.text(.24,.746,'◆  X 碳，Y 面粉',color=violet,weight='bold')
    for i,ax in enumerate(axs):
        ax.set_title(names[i],fontsize=11);ax.axhline(0,color=muted,lw=.85);ax.grid(alpha=.2)
        for j in (0,1):
            ax.plot([-.5,-.25,-.125,0,.125,.25,.5],scores[i]['sample']['margins'][j*2],['-o','--D'][j],color=[teal,violet][j],lw=2,ms=4)
        ax.set_xticks([-.5,-.25,0,.25,.5])
    fig.text(.02,.05,'横轴为注入剂量，正向指向 X，负向指向 Y。仅比较两色的相对分数，首选仍需比较十一色。',color=muted)
    fig.savefig(R/'flour.png',dpi=152);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13.2,6.5))
    fig.subplots_adjust(left=.105,right=.98,top=.78,bottom=.15,wspace=.22,hspace=.54)
    fig.text(.02,.932,'多尺度敏感度图谱',weight='bold',fontsize=16)
    fig.text(.02,.879,'上排显示末位状态相对中点的位移长度除以步长，跨物体和正负方向取均方根。下排显示三个步长的个体预测误差降幅。')
    for j,(c,h) in enumerate(zip([blue,teal,rust],steps)):fig.text(.02+.2*j,.817,'●  步长 '+str(h),color=c,weight='bold')
    for i,(a,b) in enumerate(zip(scores,prof)):
        axis=ax[0,i];axis.set_title(names[i],fontsize=11)
        lo=ax[1,i]
        for j,c in enumerate([blue,teal,rust]):
            vals=b['scaleByBlock'][j]
            axis.plot(np.arange(14,14+len(vals)),vals,color=c,linestyle=['-',':','--'][j],lw=1.9)
            lo.bar(np.arange(3)+.23*(j-1),[a['forecast'][k][j]['methods']['h14'][0]*100 for k in tasks[:3]],.22,color=c)
        axis.axvline(25.5,lw=1,color=muted,ls=':');axis.set_xlabel('块编号');axis.grid(alpha=.2)
        lo.axhline(0,color=muted,lw=.8);lo.set_xticks([0,1,2],['方向','增益','曲率']);lo.grid(axis='y',alpha=.2)
    ax[0,0].set_ylabel('末位位移 / 步长');ax[1,0].set_ylabel('hs[14] 预测 R（%）')
    fig.text(.02,.04,'虚线标注最后一个干预块 B25 之后的边界。上排是状态幅度，不能据此推断颜色变化方向。各面板纵轴独立。',color=muted)
    fig.savefig(R/'depth.png',dpi=152);plt.close(fig)
if __name__=='__main__':plot16()
