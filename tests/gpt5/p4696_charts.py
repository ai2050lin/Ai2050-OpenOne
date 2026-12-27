"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4696_stats import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4696_fonts'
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
tags=['qwen','glm','llama']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def panel(key,title,note):
    fig,axes=plt.subplots(1,3,figsize=(13,4.7))
    fig.subplots_adjust(top=.79,bottom=.245,wspace=.29,left=.06,right=.978)
    fig.text(.038,.91,title,weight='bold',fontsize=15)
    fig.text(.04,.04,note,color='#354f64')
    for tag,name,ax in zip(tags,names,axes):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e7ed')
        ax.set_title(name,pad=8)
        base=B/'aligned' if tag=='llama' else B
        d=read(base/f'{tag}_analysis.json')
        w=d['window']
        x=np.arange(5)
        if key=='diagnostic':
            diag=read(B/'diagnostic.json')[tag]
            count=d['score']['low']['joint']['changes']
            labels=['全预测','已知交互','已知加性','已知初始','初始+加性']
            vals=[diag[key]['strict'] for key in ['predicted_joint','predicted_actualI','predicted_actualAdd','observed_joint','observed_actualAdd']]
            ax.bar(x,np.asarray(vals)*100/count,width=.7,color=[gray,rust,green,blue,purple])
            for i,v in enumerate(vals):ax.text(i,100*v/count+2,str(v),ha='center')
            ax.set_ylim(0,100);ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.set_xticks(x,labels,rotation=20,ha='right')
            ax.set_title(name+'   ·   '+str(count)+' 次翻转')
        if key=='window':
            data=np.array([w[k]['recovery'] for k in ['A','B','AB','AC','BC']])*100
            y,lo,hi=data.T
            ax.bar(x,y,color=[blue,green,purple,blue,green],width=.65,yerr=[y-lo,hi-y],capsize=3,ecolor='#344e61')
            for i in x:ax.text(i,hi[i]+2,'%.1f'%y[i],ha='center',fontsize=9)
            ax.set_xticks(x,['仅 A','仅 B','A+B','关 B','关 A'])
            ax.set_ylim(0,116);ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        if key=='rescue':
            for j,(m,color,name) in enumerate(zip(['closed','wrong','recovered'],[gray,rust,green],['关闭','等幅错配','定向救援'])):
                x=np.arange(2)+(j-1)*.25
                y=np.array([w['rescue'+k][m][0] for k in 'AB'])*100
                ax.bar(x,y,width=.235,color=color,label=name)
                for i,v in zip(x,y):ax.text(i,v+(3 if v>=0 else -3),'%.0f'%v,ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
            ax.axhline(0,color=gray,lw=.8);ax.set_xticks([0,1],['A 窗口','B 窗口'])
            ax.margins(y=.21);ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            if tag=='qwen':ax.legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.11),frameon=False)
        if key=='dose':
            for k,c,l in [('linear',blue,'一阶'),('quadratic',rust,'一阶 + 二阶')]:
                a=np.array([v[k]for v in d['dose']['AB'][1:]])*100
                x=np.arange(4)
                ax.plot(x,a[:,0],marker='o',color=c,label=l)
                ax.fill_between(x,a[:,1],a[:,2],alpha=.13,color=c)
            ax.set_xticks(x,['±1/8','±1/4','±1/2','±1']);ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.set_ylim(30,105);ax.legend(loc='lower left',frameon=False)
        if key=='predict':
            r=d['score']['low'];t=r['joint']
            vals=[r[k]['strict'] for k in ['donor','add','joint']]+[t['thirdTP'],t['thirdFP']]
            ax.bar(x,vals,color=[gray,blue,green,green,rust],width=.65)
            for i in x:ax.text(i,vals[i]+1,str(vals[i]),ha='center')
            ax.set_xticks(x,['供体','加性','联合','检出','误报'])
            ax.axvline(2.5,color=gray,ls=':');ax.set_ylim(0,max(vals)*1.25)
            ax.set_xlabel('真实翻转 %s 次      第三色 %s 次'%(t['changes'],t['third']))
        if key=='case':
            v=np.load(base/tag[0]/'arms.npz')['doseAB'][0].astype(float)
            y=v[:,:,2]-v[:,:,4]
            f=y[0]-y[1];f-=f[5]
            x=np.array(doses)
            j=(f[6]-f[4])*8;h=(f[6]+f[4])*256
            ax.plot(x,f,'o-',color=green,label='实测',ms=4)
            ax.plot(x,j*x,'--',color=blue,label='一阶')
            ax.plot(x,j*x+.5*h*x*x,':',color=rust,label='一阶 + 二阶',lw=2)
            ax.set_xlabel('相同写入剂量 t')
            if tag=='qwen':ax.legend(frameon=False,fontsize=8)
    fig.savefig(B/(key+'.png'),dpi=140)
    plt.close(fig)
if __name__=='__main__':
    panel('diagnostic','误差来自哪里   |   逐项换入实测值后，严格翻转命中率怎样变化','仅看低领先样本，柱上为命中数。第一柱是封存预测，其余为事后诊断。加性指替换后的接收者与供体主效应之和。')
    panel('window','四格交互恢复率   |   相同层号在三个模型中的作用不同','A 为 B20–25，B 为 B26–31。关窗时其余层开放。误差线为 113 个四物组整组重抽的 95% 区间。')
    panel('rescue','关闭后回补   |   写回正确的方向和等幅错配有什么区别','只测第一问。恢复率为负表示比直接预测零交互误差更大。每个模型、每个窗口独立比较。')
    panel('dose','相同中点和方向   |   小步估计能解释多大范围的响应','A+B 同时施加，按 ±1/16 估计局部斜率和曲率。纵轴为两个接收者响应差的恢复率，阴影为整组重抽 95% 区间。')
    panel('predict','供体领先不超过 1 分   |   左三柱为严格翻转命中数，右两柱为第三色事件','低领先分组只用于评分。严格翻转需要接收者原赢家和替换后赢家同时正确。第三色检出仅判事件发生。')
    panel('case','土豆皮与甜椒   |   相同写入如何改变两者的棕色与绿色分差','纵轴为土豆皮减甜椒的棕绿分差，相对 t=0。正向偏向 collard，负向偏向 cucumber slice。首问，A+B 联合。')
