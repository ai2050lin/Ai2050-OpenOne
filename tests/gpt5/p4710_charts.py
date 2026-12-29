"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4710_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4710_fonts'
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
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def draw(key,title,caption,labels,data,error=True,shades=None):
    fig,axs=plt.subplots(1,3,figsize=(13,4.4),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,left=.14,bottom=.24,wspace=.15,right=.985)
    fig.text(.035,.895,title,weight='bold',fontsize=15)
    fig.text(.035,.045,caption,fontsize=10)
    points=np.array(data)
    x=np.arange(len(labels))[::-1]
    a=min(0,points.min());b=max(0,points.max());span=max(b-a,1e-5)
    for ax,name,v in zip(axs,names,points):
        ax.set_title(name,pad=10)
        ax.set_yticks(x,labels)
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2eaef')
        ax.axvline(0,color=gray,lw=.85)
        ax.set_xlim(a-(.08 if error or a>=0 else .28)*span,b+.30*span)
        ax.set_ylim(-.6,len(x)-.4)
        for idx,pos in enumerate(x):
            col=shades[idx] if shades else blue
            if error:
                mid,lo,hi=v[idx]
                ax.plot([lo,hi],[pos,pos],lw=2,color=col)
                ax.scatter([mid],[pos],s=34,color=col,zorder=3)
                val=f'{mid:+.1f}'
            else:
                mid=hi=v[idx];val=f'{mid:.0f}' if key in ('low','selection')else f'{mid:.2f}'
                ax.barh(pos,mid,height=.58,color=col)
            side=-1 if not error and mid<0 else 1
            ax.text(hi+side*.03*span,pos,val,va='center',ha='left'if side>0 else 'right',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)

from p4710_causal import load
def route():
    docs=[read(R/f'{t}_causal.json')for t in MODELS]
    draw('roles','换指之后，哪条路径改变颜色更多？','提示词 V 效应减六处状态效应，单位为色分差。正值偏向 V，负值偏向六处。各模型按单问异色组双向平均，区间为 95%。',
        ['背景 A','背景 B','第三物 object','第三物 item'],[[x[0]for x in d['adv']['cells']]for d in docs],shades=[blue,blue,rust,green])
    d=docs[1];u=d['transfer'];v=d['windows']
    fig,axs=plt.subplots(1,2,figsize=(12.6,5.1))
    fig.subplots_adjust(left=.16,right=.97,top=.76,bottom=.21,wspace=.46)
    fig.text(.03,.9,'GLM-4-9B    /    更换信息来源与分段替换提示 V',weight='bold',fontsize=15)
    fig.text(.03,.825,'同一组物体与原词指向，比较新增第三件物体 O 与等长背景 A。横轴单位均为颜色分差。',fontsize=10)
    for col,ax in enumerate(axs):
        ax.axvline(0,color=gray,lw=1)
        ax.grid(axis='x',color='#dbe5e9')
        ax.tick_params(axis='y',length=0)
        if col==0:
            labels=['六处位移','提示 V 位移','两种位移','首句 K/V','后续材料 K/V','提示 K']
            data=[[u[k]['decrease']for k in ['Hsource','Vsource','bothSources','front','names','cueK']]]
            ax.set_xlabel('换源后，原路径优势差缩小多少')
        else:
            labels=['B14–19','B20–25','B26–31','B32–39']
            data=[[v[k][j]['OvsA'][0]for k in ['14','20','26','32']]for j in ['only','loss']]
            ax.set_xlabel('提示 V 单换效应的 O 减 A')
        x=np.arange(len(labels))[::-1]
        ax.set_yticks(x,labels)
        for ii,row in enumerate(data):
            color=(green,rust)[ii]
            for j,(mid,lo,hi)in enumerate(row):
                y=x[j]+(.13-.26*ii if col else 0)
                ax.plot([lo,hi],[y,y],color=color,lw=2)
                ax.scatter([mid],[y],color=color,s=32,zorder=4)
        ax.set_ylim(-.62,len(x)-.4)
    fig.text(.03,.04,'左图为原差减换源后差值，正值表示缩小。右图青色表示只换该窗，棕色表示由全换中去掉该窗的损失。各窗不宜相加。',fontsize=10)
    fig.savefig(R/'glm.png',dpi=155);plt.close(fig)
def forecasts():
    docs=[read(R/f'{t}_metrics.json')for t in MODELS]
    data=[[np.array(d['init']['main'][m][k])*100 for k in ['C','D']for m in ['pair0','pair8','pair14','lex14']]for d in docs]
    draw('pair','正反题的共同水平与有符号半差   /   新物、新词族','误差降幅（%）。共同水平以旧题均值为基准，半差以零为基准。简化核只改半差预测，共同水平沿用 hs[14]。',
        [k+' · '+m for k in ['共同','半差']for m in ['嵌入','hs[8]','hs[14]','简化核']],data,shades=[gray,blue,green,rust]*2)
    data=[[np.array(d['dose'][k][s]['type']['R'])*100 for k in ['blind','natural']for s in ['positive','negative']]for d in docs]
    draw('shape','旧词族的饱和曲线能否预测新物体？','相对各自维持原值的误差降幅（%）。全预测只用预报的正反题分数，已知端点使用真实自然正反题。每题未用干预结果拟合。',
        ['全预测 · 范围内','全预测 · 反向','已知端点 · 范围内','已知端点 · 反向'],data,shades=[blue,blue,green,green])
def case():
    doc,y,cal,pr,co,z=load('glm')
    ii=[336,344]
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.7))
    fig.subplots_adjust(left=.135,right=.97,top=.76,bottom=.21,wspace=.39)
    fig.text(.028,.9,'GLM    /    同一句「找 happy 那件物体」，改首句后走哪条路？',fontsize=14,weight='bold')
    fig.text(.028,.819,'竹勺对咖啡派   ·   绿减棕为正偏绿，为负偏棕。白色等其他候选仍可能获胜。',fontsize=10)
    for j,ax in enumerate(axs):
        ys=np.arange(5)[::-1];ax.set_yticks(ys,['自然','只换六处','只换提示 V','互换 K 再换六处','互换 K 再换 V'])
        ax.tick_params(axis='y',length=0);ax.axvline(0,color=gray,lw=.8)
        ax.set_xlim(-4.7,3.4)
        ax.set_title(['A   ·   普通背景','O   ·   首句新增梨皮'][j],fontsize=11)
        for u,w in zip(ys,[y,z['0'],z['1'],z['cueKH'],z['cueKV']]):
            r=w[ii[j]];m=r[4]-r[2]
            col=green if m>0 else rust
            win={'white':'白','brown':'棕','green':'绿'}[colors[r.argmax()]]
            ax.barh(u,m,height=.52,color=col)
            ax.text(m+(.1 if m>0 else -.1),u,f'{m:+.2f} · {win}',ha='left'if m>0 else 'right',va='center',fontsize=9)
    fig.text(.028,.04,'条旁汉字是十一色实际赢家。互换 K 时提示词、位置和物体名称不动，只借用另一种背景下这个词的注意力键。',fontsize=9)
    fig.savefig(R/'case.png',dpi=160);plt.close(fig)
def keys():
    d=read(R/'keyscore.json')
    fig,axs=plt.subplots(1,2,figsize=(12.7,5.15))
    fig.subplots_adjust(top=.78,left=.15,right=.985,bottom=.195,wspace=.42)
    fig.text(.026,.91,'GLM    /    只换同一提示词的 K，主导路径能否反转？',fontsize=15,weight='bold')
    fig.text(.026,.84,'横轴为三物 O 与背景 A 的路径优势差。原始值为正，负值表示相对优势发生反转。按异色组重抽 95% 区间。',fontsize=10)
    for ax,rows in zip(axs,[[('0','原样'),('7','提示 K 整换'),('angle','只换方向'),('scale','只换范数'),('noise','等幅乱序'),('other','同词异物 K 差')],
        [('1','B14–19'),('2','B20–25'),('4','B26–39'),('3','B14–25'),('5','排除 B20–25'),('6','排除 B14–19')]]):
        ax.set_yticks(range(6),[b for a,b in rows][::-1])
        ax.set_xlim(-5.8,6.1);ax.set_ylim(-.7,5.7)
        ax.axvline(0,color=gray,lw=1);ax.grid(axis='x',color='#dbe5e9')
        ax.tick_params(axis='y',length=0)
        for n,(k,label)in enumerate(rows):
            a,b,c=d[k]['delta'];col=green if c<0 else blue if b>0 else gray
            ax.plot([b,c],[5-n]*2,color=col,lw=2)
            ax.scatter([a],[5-n],color=col,zorder=3)
            ax.text(c+.16,5-n,f'{a:+.2f}',va='center')
    fig.text(.026,.035,'同词异物保持描述词、模板和顺序，只换另一组物体产生的 K 差。右图为分层交换。补测使用已看过结果的材料。',fontsize=10)
    fig.savefig(R/'keys.png',dpi=160);plt.close(fig)
if __name__=='__main__':route();forecasts();case();keys()
