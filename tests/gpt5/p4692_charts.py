"""Offline scientific charts. Descriptive plots for the frozen contrasts."""
from p4692_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4692_fonts'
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

def readout(m,key):
    return read(B/f'{m}_{key}.json')
def labels(ax,items):
    ax.set_xticks(np.arange(len(items)),items)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.15)
f,axes=panel('樱桃换入其他物体的 V 后，哪种颜色胜出？','hs[14] 问尾固定。每一组都使用原模型的颜色分数，图中展示三种竞争色。其他八色也参与判定。',5.8)
for m,ax in zip(models,axes):
    case=readout(m,'effect')['case']
    keys=['native','like','outside','control','different']
    vals=np.array([case['values'][k+'_full']for k in keys])
    for i,(word,name,c)in enumerate([('red','红',rust),(case['competitor'],'黄'if m=='qwen'else'绿',green),('white','白',gray)]):
        ax.bar(np.arange(5)+.25*(i-1),vals[:,colors.index(word)],width=.24,color=c,label=name)
    labels(ax,['原样','草莓','狐狸'if m=='qwen'else'知更鸟','非物名','芒果'if m=='qwen'else'梨'])
    ax.set_ylim(0,vals.max()*1.18)
    ax.legend(loc='upper center',ncol=3,frameon=False)
save(f,'case','GLM 换入梨后，白 11.0889、绿 11.0397、红 8.2184。白以 0.0492 的优势胜出。供体是按各模型自己的原赢家配对的。')
f,axes=panel('改变发生在什么位置，影响了赢家翻转率','蓝绿柱为同类异色。非物名对照把完全相同的 V 改变量移到紧跟物名的等长位置。',5.6)
for m,ax in zip(models,axes):
    d=readout(m,'effect')
    arms=['like','different','outside','control']
    counts=[d['states'][k]['changed']for k in arms]
    bars=ax.bar(np.arange(4),np.array(counts)/d['n'],width=.6,color=[blue,green,purple,gray])
    ax.bar_label(bars,labels=[f"{i}/{d['n']}"for i in counts],padding=3)
    labels(ax,['同类同色','同类异色','异类同色','非物名'])
    ax.set_ylim(0,1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
save(f,'transfer','只纳入三类供体齐全的测试物体。两模型分别按首问的十一色赢家分组，分母和供体可能不同。')
f,axes=panel('固定异色物名 V 后，分别删除和回补问尾分量','误差参照同一异色 V 条件下的完整问尾。每次从同物体另一问法取等范数分量，纵轴为十一色均方误差。',5.6)
for m,ax in zip(models,axes):
    data=readout(m,'effect')['restored']['different']
    vals=[data[l][mode]['value'][0]for l in 'CD'for mode in ['remove','rescue']]
    bars=ax.bar(np.arange(4),vals,width=.62,color=[gray,green,gray,blue])
    labels(ax,['删共同 C','救共同 C','删余项 D','救余项 D'])
    ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set_ylim(0,.2)
save(f,'rescue','回补改善表示该分量可跨问法复用。它恢复的是换入 V 后的输出分布，原物体颜色另用恢复天然 V 的条件检验。')

f,axes=panel('新物名与新问法：谁会在换 V 后胜出？','只看供受体自然赢家不同的题，按模型分别计数。事后分组用于解释，提前预测时没有输入赢家。',5.6)
for m,ax in zip(models,axes):
    post=readout(m,'diagnostic')['unequal']
    scores=readout(m,'score')['joint']['patch']
    heights=[post['toDonor'],post['kept'],post['neither']]
    bars=ax.bar(np.arange(3),np.array(heights)/post['n'],width=.6,color=[green,blue,rust])
    labels(ax,['改选供体颜色','保留原色','第三色夺位'])
    ax.set_ylim(0,1.)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.bar_label(bars,labels=[f"{n} / {post['n']}"for n in heights],padding=3)
save(f,'prediction','提前预测换 V 且两端赢家都对，Qwen 为 20/411，GLM 为 11/412。这里的分母是实际翻转次数，含供受体原本同色的翻转。')
f,axes=panel('真别名能否比同属同色错物更好地恢复原分数？','横轴为错物减真别名的十一色均方误差。正值有利于真别名，横线为按属重抽的 95% 区间。',5.6)
for m,ax in zip(models,axes):
    tab=read(B/'alias_score.json')[m]
    ax.axvline(0,color=gray,lw=1,ls='--')
    for j,mode in enumerate(['common','latin','matched']):
        mid,lo,hi=tab[mode]['advantage']
        ax.errorbar(mid,j,xerr=[[mid-lo],[hi-mid]],fmt='o',color=green if j==2 else blue,capsize=4)
        ax.text(mid,j+.19,f"{mid:+.3f}",ha='center',fontsize=9)
    ax.set_yticks([0,1,2],['俗名接收','学名接收','双向合计'])
    ax.set_ylim(-.45,2.65)
    ax.grid(axis='x',alpha=.2)
save(f,'alias','真假供体词片数匹配。Qwen 194 个方向，GLM 191 个方向。两模型各方向区间都跨零，横轴范围分别显示。')
f,axes=panel('供体原本赢得越稳，替换 V 后越容易跟随它','横轴为供体在自然回答中第一名领先第二名的分数。只统计供受体原赢家不同的题。分组为事后诊断。',5.7)
for m,ax in zip(models,axes):
    tab=readout(m,'alignment')
    records=[tab[key] for key in ['small','medium','large']]
    for i,(key,name,c)in enumerate([('toDonor','跟随供体',green),('third','第三色夺位',rust)]):
        bars=ax.bar(np.arange(3)+.34*(i-.5),[r[key]/r['n']for r in records],width=.33,color=c,label=name)
        ax.bar_label(bars,labels=[f"{r[key]}/{r['n']}"for r in records],padding=3,fontsize=9)
    ax.set_ylim(0,1.25)
    ax.legend(loc='upper center',ncol=2,frameon=False)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    labels(ax,['≤ 1','1 至 3（含 3）','> 3'])
save(f,'boundary','两柱之外的剩余比例为保留原物颜色。分组依赖实测供体端点，不能直接用作未见物体的提前预测成绩。')
