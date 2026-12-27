"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4688_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4688_fonts'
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
names=['Qwen3-14B','GLM-4-9B']
def panel(title,subtitle,h=5):
    f,axs=plt.subplots(1,2,figsize=(12,h))
    f.subplots_adjust(top=.727,bottom=.215,left=.082,right=.973,wspace=.265)
    f.text(.032,.904,title,fontsize=16,weight='bold')
    f.text(.032,.817,subtitle)
    for a,n in zip(axs,names):a.set_title(n,pad=12)
    return f,axs
def save(f,key,note):
    f.text(.032,.051,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=145)
    plt.close(f)

import csv
stats=[read(B/f'{t}_metrics.json')for t in models]
checks=[read(B/f'{t}_diagnostic.json')for t in models]
alias=[read(B/f'{t}_aliases.json')for t in models]
layers=[]
for t in models:
    with (B/f'{t}_layers.csv').open(encoding='utf-8-sig')as fid:layers.append(list(csv.DictReader(fid)))
def curve(rows,key):return np.array([float(r[key]or 'nan')for r in rows])
f,axs=panel('物名 V 形成图谱  ·  同一段输入，问里面和外面有何不同？','新问法，96 个物体。V 为物名各词元的平均值，W 为通过注意力写向末四位的十一色投影。',5.5)
for a,rows in zip(axs,layers):
    for key,label,c in [('commonV','物名 V 共同能量',gray),('commonW','写入 W 共同能量',green)]:
        a.plot(curve(rows,key),color=c,lw=2,label=label)
    a.axvspan(26,31,color='#e8f0f7',zorder=-1)
    a.set(ylim=(0,1.17),xticks=[0,4,8,14,20,26,31,39],xlim=(0,39),xlabel='模型块（从 0 开始）')
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
    a.grid(axis='y',alpha=.13)
save(f,'reuse','按问法和部位分组，均值能量除以总能量。V 不随之后的问词改变受因果掩码约束。共同能量包含固定词、位置和背景。')
f,axs=panel('秋葵与其他物体  ·  物名在各层写向哪种颜色？','新问法询问外侧。每行一个物体，每列一个模型块。橙色偏向绿色答案，蓝色偏向白色答案。',6.1)
f.subplots_adjust(left=.12,right=.945,bottom=.245,wspace=.33)
for a,t in zip(axs,models):
    x=np.load(B/t[0]/'direct.npy')[:,4::12].sum(2)
    raw=(x[:,:,9]-x[:,:,4]).T
    cap=np.quantile(abs(raw),.98)
    im=a.imshow(raw,aspect='auto',cmap='RdBu',vmin=-cap,vmax=cap,interpolation='nearest')
    a.set(yticks=[0,12,30,53,64,80,95],yticklabels=['红毛丹','苹果','莲藕','秋葵','蛇瓜','四棱豆','Santol'],xticks=[0,4,8,14,20,26,31,39],xlabel='模型块')
    a.axhline(63.5,color='#142d42',lw=.7)
    f.colorbar(im,ax=a,orientation='horizontal',fraction=.055,pad=.2,format='%.2g',aspect=35)
save(f,'signed','固定原表顺序，线下为新增 32 物。色标为各模型白减绿投影，按绝对值 98% 分位截色，不是最终答案。逐层原值见 direct.npy。')
f,axs=panel('哪些层的物名 V 变化最能影响输出？','分别在四段对物名 V 施加 ±10% 的扰动，比较末端十一色分数变化的中心差分。',5.3)
for a,r in zip(axs,stats):
    e=r['effect']
    val,lo,hi=np.array(e['slopes']+[e['gain']]).T
    bars=a.bar(range(5),val,color=[blue,blue,green,blue,gray],width=.62)
    a.errorbar(range(5),val,yerr=[val-lo,hi-val],fmt='none',color='#182b41',capsize=3)
    a.bar_label(bars,fmt='%.3f',padding=9)
    a.set(xticks=range(5),xticklabels=['B14–19','B20–25','B26–31','B32–39','全段'],ylim=(0,max(hi)*1.23),ylabel='十一色响应增益的均方根')
    a.grid(axis='y',alpha=.15)
save(f,'gain','每模型 96 个物体、192 题，按物体重抽 95% 区间。四段方向可互相抵消，各柱高度不能直接相加。')
f,axs=panel('预报新问法  ·  从哪一层开始能看出物体差异？','按外侧、内侧分别扣除共同均值。纵轴为相对模板零残差的误差下降，负值表示预测更差。',5.6)
for a,r in zip(axs,stats):
    for key,label,c in [('W','有符号写入',green),('G','响应增益',rust),('Y','初始边界',blue),('change','换部位后的增益变化',gray)]:
        mid,lo,hi=np.array([r['newFrame'][k]['metrics'][key]['gain']for k in ['0','4','8','14']]).T
        a.plot(range(4),mid,color=c,label=label,lw=2,marker='o')
        a.fill_between(range(4),lo,hi,color=c,alpha=.08)
    a.axhline(0,color=gray,lw=.8,ls='--')
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set(xticks=range(4),xticklabels=['嵌入','hs[4]','hs[8]','hs[14]'])
    a.legend(loc='upper left',ncol=2,frameon=False,fontsize=8)
    a.margins(y=.33)
save(f,'prediction','仅第一、第二问法的 32 个开发物体用于训练。所有预测在测试进入 B14 前封存。分数误差下降不保证赢家预测改善。')
f,axs=panel('为何预测错了赢家？  ·  分开核对起点与响应增益','两侧小步共 384 次。依次代入真实起点或真实增益以定位误差。灰柱为事后诊断。',5.6)
f.subplots_adjust(left=.135,wspace=.48)
for a,res in zip(axs,checks):
    vals=[sum(res[t]['table'][k]['hit']for t in ['low','high'])for k in ['early','oracleGain','oracleStart','bands','initial']]
    bars=a.barh(range(5),vals,color=[blue,gray,gray,gray,green],height=.57)
    a.invert_yaxis();a.set(yticks=range(5),yticklabels=['全提前预测','给真实增益','给真实起点','起点＋分段增益','只沿用初始赢家'],xlim=(0,425),xlabel='命中数 / 384')
    a.bar_label(bars,padding=4)
save(f,'boundary','多数小步不改赢家，沿用初始赢家是强基线。分段增益来自另外八条干预臂。真实起点和增益均不计为提前预测。')

f,axs=panel('秋葵  ·  同一物名，改问内侧后响应怎样改变？','新问法第 640、641 行。蓝色问外侧，绿色问内侧。纵轴大于零表示白色分数高于绿色。',5.3)
for a,t in zip(axs,models):
    z=dict(np.load(B/t[0]/'arms.npz'))
    for i,label,c in [(640,'外侧',blue),(641,'内侧',green)]:
        vals=[z[k][i,9]-z[k][i,4]for k in ['zero','low','base','high']]
        a.plot(range(4),vals,color=c,marker='o',lw=2,label=label)
        for j,v in enumerate(vals):a.annotate(f'{v:+.2f}',(j,v),xytext=(0,9 if i==641 else -15),textcoords='offset points',ha='center',color=c)
    a.axhline(0,ls=':',color=gray)
    a.legend(loc='lower left',ncol=2,frameon=False)
    a.set(xticks=range(4),xticklabels=['归零','90%','原样','110%'],xlabel='物名 V 强度（分类刻度）',ylabel='白色减绿色')
    a.margins(y=.36,x=.12)
save(f,'okra','0.9 与 1.1 的分差之差除以 0.2 得局部增益。归零为大幅消融。这里只看白绿两色，正式赢家取十一色。')
f,axs=panel('跨名称复用  ·  同一物体的另一种叫法，比同色错物更近吗？','正值表示更接近原物。按物体等权，线段为 95% 重抽区间。只比较内外异色、同框两个模型都答对的组合。',5.6)
f.subplots_adjust(left=.154,wspace=.60)
for a,r in zip(axs,alias):
    labs=[]
    for j,(key,label) in enumerate([('strict_A_diff','等长异名'),('disjoint_A_diff','等长无重叠'),('relaxed_A_diff','不限长异名'),('strict_S_diff','等长同干改述')]):
        if key not in r:labs.append(label+' · 缺测');continue
        u=r[key]
        labs.append(f"{label} · {u['n']} 物")
        v,l,h=u['gain']
        a.errorbar(v,j,xerr=[[v-l],[h-v]],fmt='o',color=green if j==0 else blue,capsize=5,lw=2)
        a.annotate(f'{v:+.3f}',(v,j),xytext=(0,9),textcoords='offset points',ha='center')
    a.set(yticks=range(len(labs)),yticklabels=labs,ylim=(3.45,-.63),xlabel='去标注色后，错物距离减异名距离')
    a.axvline(0,ls='--',color=gray)
    a.margins(x=.2)
save(f,'identity','等长指错物与异名在两种分词器下都等长。不同筛选行存在重合。比较固定部位操作造成的响应，未训练或编辑模型。')
