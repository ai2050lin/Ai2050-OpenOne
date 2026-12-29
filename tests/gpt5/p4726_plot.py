"""Standalone local scientific figures."""
from p4726_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4726')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':125})
pal=['#176b78','#b85418','#56609a','#8499aa','#b34159']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
data=[read(R/t/'effects.json')['within'] for t in MODELS]
def create(title,cap,h=3.65):
    fig,axes=plt.subplots(1,3,figsize=(11.5,h))
    for ax,name in zip(axes,names):
        ax.set_title(name,fontsize=11,pad=9)
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
    fig.suptitle(title,fontsize=14,fontweight='bold',y=.96)
    fig.text(.5,.033,cap,fontsize=9,ha='center')
    return fig,axes
def save(fig,name):
    fig.tight_layout(rect=(0,.07,1,.92),w_pad=2)
    fig.savefig(R/(name+'.png'),bbox_inches='tight')
    plt.close(fig)
fig,axes=create('相同向量进入两种问题，垂直方向的相对增益从哪里分化？','学名 · 122 对同属异色植物 · 统一 15 词读出 · g = (垂直能量 − 原向能量) / (垂直能量 + 原向能量) · 中间点为提前读出')
for ax,tg,r in zip(axes,MODELS,data):
    m=r['latin']['modes'];k=read(R/f'{tg}.json')['model']['blocks']-4
    for q,label in enumerate(['花色','花季']):
        v=[m['L'+str(i)]['g'][q] for i in range(4)]
        ax.plot(v,marker='o',color=pal[q],label=label)
    ax.axhline(0,color='#456',lw=.7);ax.set_xticks(range(4),[f'B{j} 后'for j in range(k,k+4)])
    ax.legend(ncol=2,frameon=False,fontsize=8)
save(fig,'trace')
fig,axes=create('阻断哪条分支，最能改变最终的跨问题增益差？','主面板 · 横轴为完整路径减钳制后，单位为 g 差值 · 误差线为按物种对重抽的 18 项校正区间',4.25)
for ax,tg,r in zip(axes,MODELS,data):
    m=r['latin']['modes'];k=read(R/f'{tg}.json')['model']['blocks']-3
    labs=[]
    for j in range(6):
        u=j//2;kind=['att','mlp'][j%2]
        labs.append(f'B{k+u} '+['注意力','MLP'][j%2])
        v,l,h=m[kind+str(k+u)]['fullMinusClamp']
        ax.errorbar(v,5-j,xerr=[[max(0,v-l)],[max(0,h-v)]],capsize=4,fmt='o',color=pal[j%2])
    ax.axvline(0,color='#456',ls='--',lw=.9)
    ax.set_yticks(range(6),labs[::-1],fontsize=9);ax.set_ylim(-.5,5.5)
save(fig,'clamp')
fig,axes=create('共同响应之外，还有多少个体差？','沿原方向和垂直方向分别比较两株的响应 · 两株半差能量占总能量的百分比 · 同一对共用扰动向量')
for ax,r in zip(axes,data):
    for j,(k,n)in enumerate([('latin','学名'),('alias','俗名')]):
        v=100*np.array(r[k]['individualShare']).flatten()
        ax.bar(np.arange(4)+.18*(2*j-1),v,.35,color=pal[j],label=n)
    ax.set_xticks(range(4),['色 · 原','色 · 垂','季 · 原','季 · 垂'])
    ax.legend(ncol=2,frameon=False,fontsize=8);ax.set_ylabel('%')
save(fig,'components')
fig,axes=create('同一方向的反应是变强了，还是另一方向衰减得更快？','122 对学名 · 统一读出后的正反半差平方和 · 不同模型纵轴独立 · 实线为原方向，虚线为垂直方向',4.2)
for ax,r,tg in zip(axes,data,MODELS):
    m=r['latin']['modes'];k=read(R/f'{tg}.json')['model']['blocks']-4
    v=np.array([m['L'+str(i)]['energy']for i in range(4)])
    for q,lab in enumerate(['花色','花季']):
        for j,l in enumerate(['原','垂']):
            ax.plot(v[:,q,j],'-o' if not j else '--s',label=lab+' · '+l,color=pal[q],markersize=4)
    ax.set_ylim(0,v.max()*1.38);ax.set_xticks(range(4),[f'B{j} 后'for j in range(k,k+4)])
    ax.legend(ncol=2,frameon=False,fontsize=8)
save(fig,'absolute')
fig,axes=create('跨问题差异来自哪一组候选词？','主组学名 · 三个分量使用同一分母，合计为花季减花色的相对增益差 · 补充分析，非独立检验',3.9)
for ax,tg in zip(axes,MODELS):
    q=read(R/tg/'axes.json')['L3']['within_latin_season']
    a=[*q['credit'],sum(q['credit'])]
    bars=ax.bar(range(4),a,width=.63,color=pal[:4])
    ax.set_xticks(range(4),['色内','季内','组间','合计'])
    ax.bar_label(bars,fmt='%+.3f',padding=3,fontsize=9)
    ax.axhline(0,color='#456',lw=.7);ax.set_ylim(min(0,min(a))-.07,max(0,max(a))+.07)
save(fig,'answers')
fig,ax=plt.subplots(figsize=(8.5,3.6))
z=np.load(R/'qwen/stages.npy').astype(float)[:,0]
for i,l in enumerate(['花色','花季']):
    v=center(z[:,1:5,i][:,:,words])
    e=(norm2(v[:,::2]-v[:,1::2])/4)
    g=(e[:,1]-e[:,0])/e.sum(1)
    ax.plot(g,'o-',label=l,color=pal[i],lw=2)
    for j,y in enumerate(g):ax.annotate(f'{y:+.3f}',(j,y),xytext=(0,7 if i else -16),textcoords='offset points',ha='center',color=pal[i])
ax.set_xticks(range(4),['B36 注入后','B37 后','B38 后','B39 后'])
ax.set_ylim(-.74,.42);ax.set_xlim(-.22,3.25);ax.axhline(0,c='#456',lw=.7)
ax.set_title('Iris aphylla  ·  只换问题，同一对方向的相对增益 g 逐步分开')
ax.legend(frameon=False,loc='upper left');ax.set_ylabel('垂直占优 ↑     原方向占优 ↓')
fig.tight_layout();fig.savefig(R/'iris.png');plt.close(fig)
fig,axes=create('从哪一层开始能预报两株植物的自然花色分差？','122 对同属异色 · 学名花色 55 项分差 RMSE · 各自除以固定均值误差，低于 1 表示优于基线',3.85)
for ax,tg in zip(axes,MODELS):
    p=read(R/tg/'pred.json')['within']['latin']
    for j,label in enumerate(['共同水平','个体半差']):
        vals=[p[t]['rmse'][j]/p['fixed']['rmse'][j] for t in ('lex','h0','h8','h14')]
        ax.plot(vals,'o-',label=label,color=pal[j])
    ax.axhline(1,c='#456',ls='--',lw=.8);ax.set_ylim(.6,1.45)
    ax.set_xticks(range(4),['词形','嵌入','hs8','hs14']);ax.legend(ncol=2,fontsize=8,frameon=False)
save(fig,'predict')
fig,axes=create('同一物种换名后，响应的个体部分还能对齐吗？','同属 122 对 · 学名与俗名两株响应半差的合并余弦 · 严格组 88 对，额外去除词片 ID 和英文单词重叠',3.85)
for ax,tg in zip(axes,MODELS):
    p=read(R/tg/'identity.json')
    for j,label in enumerate(['花季两方向','单一随机方向']):
        vals=[p[g][['joint','random'][j]]['alignment'][0]for g in ['within','strict','new']]
        ax.bar(np.arange(3)+.19*(2*j-1),vals,.36,label=label,color=pal[j])
    ax.set_xticks(range(3),['同属','同属严格','异属新属'])
    ax.set_ylim(-.05,.72);ax.legend(fontsize=8,frameon=False)
save(fig,'alias')
fig,axes=create('换一组写入方向，花季与花色的增益差会反转吗？','同一物体对、同一剂量和 15 词读出 · 点为花季减花色的 g 差 · 线段连接只改变写入来源的两次测量',4.05)
for ax,tg in zip(axes,MODELS):
    a=read(R/tg/'effects.json')
    for j,(group,form)in enumerate([('within','latin'),('within','alias'),('new','latin'),('new','alias')]):
        m=a[group][form]['modes']
        z=[m[k]['contrast'][0]for k in ['allS3','allC3']]
        ax.plot([j,j],z,c='#9baab3',lw=2,zorder=2)
        for k,l in enumerate(['花季源','花色源']):
            ax.scatter(j,z[k],s=44,c=pal[k],marker='o'if not k else 's',label=l if not j else None,zorder=3)
    ax.axhline(0,c='#456',lw=.8,ls='--');ax.set_ylim(-.34,.42)
    ax.set_xlim(-.45,3.45);ax.set_xticks(range(4),['同属\n学名','同属\n俗名','新属\n学名','新属\n俗名'])
    ax.legend(fontsize=8,ncol=2,loc='upper center',frameon=False)
save(fig,'swap')
