"""Offline scientific figures for the local Phase 4730 report."""
from p4730_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4730')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':120})
model=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#08776f','#b85621','#435aa4','#859aad']
def graph(name,title,caption,fn):
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for i,(a,t) in enumerate(zip(axes,MODELS)):
        a.set_title(model[i],fontsize=11,pad=9)
        a.grid(axis='y',color='#dfe7ea',lw=.65);a.set_axisbelow(True);a.tick_params(labelsize=8)
        fn(i,a,R/t)
    fig.subplots_adjust(left=.06,right=.985,top=.775,bottom=.22,wspace=.28)
    fig.text(.03,.92,title,fontsize=14,weight='bold')
    fig.text(.03,.043,caption,fontsize=9)
    fig.savefig(R/(name+'.png'));plt.close(fig)
def bar(a,labels,vals,colors,scale=100):
    pts=np.array(vals)*scale
    span=max(pts.max(),0)-min(pts.min(),0)
    a.axhline(0,color='#455568',lw=.8)
    for j,(v,l,r) in enumerate(pts):
        a.bar(j,v,color=colors[j],width=.66)
        a.plot([j,j],[l,r],color='#23394a',lw=1.3)
        a.annotate(f'{v:+.1f}',(j,r if v>=0 else l),xytext=(0,5 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
    a.set_ylim(min(0,pts.min())-span*.19,max(pts.max(),0)+span*.21)
    a.set_xticks(range(len(labels)),labels)
def cancel(i,a,d):
    y=read(d/'stats.json')['overall'];z=read(d/'competition.json')['color']
    bar(a,['整体','两株差','整体','两株差'],[y['all_netR'],y['gap_netR'],z['raw_netR'],z['individual_netR']],[pal[1],pal[0]]*2)
    a.axvline(1.5,color='#bdc8ce',lw=.9)
    a.text(.23,.94,'15 词',ha='center',transform=a.transAxes,fontsize=8)
    a.text(.75,.94,'仅 11 色',ha='center',transform=a.transAxes,fontsize=8)
def pathway(i,a,d):
    s=read(d/'stats.json')['factorial']['X']
    bar(a,['末位','物名','问尾','三方交互'],[s[k]for k in ['S','N','T','SNT']],pal)
def prediction(i,a,d):
    s=read(d/'stats.json')['forecast']['main']
    bar(a,['词形','嵌入','hs8','hs14','物名池'],[s[k]for k in ['lex','cross0','cross8','cross14','pool14']],[pal[3],pal[3],pal[2],pal[0],pal[1]])
def example(i,a,d):
    sm=read(d/'check.json')['sample']
    ys=np.array([sm[k]['X']['odd']for k in '0127'])
    x=np.arange(4);a.plot(x,ys,lw=1.6,color=pal[2],marker='o')
    for j,y in enumerate(ys):
        a.annotate(f'{y:.5f}',(j,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    a.margins(x=.18,y=.26)
    a.set_xticks(x,['原样','换末位','换物名','全换'])
graph('cancel','剩余方向 R  ·  对整体响应与两株响应差的有符号贡献（%）','负值表示抵消，正值表示与完整变化同向。每个模型固定四条写入方向，线段为按属重抽的 98.33% 区间。',cancel)
graph('path','等长物名的八格交换  ·  对两株响应差的有符号贡献（%）','三个位置因素分别来自末位接收状态、物名 K/V 和其余前缀 K/V。双因素项在两株的对角差中代数抵消。',pathway)
graph('forecast','未见属与 Usual 问法  ·  个体半差预测相对零预测的降误差（%）','152 对、137 属。嵌入、hs8 和 hs14 用同一交互核，末柱只用 hs14 物名池。线段为 98.33% 区间。',prediction)
graph('example','Chaenactis santolinoides  ·  白减黄分差的正负注入半差','Usual 花色问，第一条固定方向。三种更换均从原样独立开始，全换对应同属参照 C. alpigena。各图纵轴范围不同。',example)
def change(i,a,d):
    z=read(d/'balance.json')
    common=z['C']['orth_err'];gap=z['D']['orth_err']
    bar(a,['两株均值','两株半差'],[common,gap],[pal[2],pal[1]])
    a.set_ylim(-4,65)
graph('angle','允许每题单独调整一次最佳幅度后，仍无法复原的响应平方（%）','用实测终点给投影 E 的响应拟合一个最优标量，四个方向和 15 词共同计分。仅诊断方向和形状变化，不是提前预测。',change)

