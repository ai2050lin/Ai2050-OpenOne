"""Static local figure. Pair interactions and held-out forecasts."""
from p4751_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4751')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})

fig,axes=plt.subplots(1,2,figsize=(11,4.45))
fig.subplots_adjust(left=.115,right=.97,top=.74,bottom=.22,wspace=.36)
cols=['#1867a0','#078373','#af572a']
fig.text(.04,.917,'词片选择与内容的配合  |  256 对同色植物',fontsize=16,weight='bold')
for j,(k,name) in enumerate(zip(MODELS,['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'])):
    r=read(R/(k+'_scores.json'));s=r['sets']['all']
    a,b=axes
    pos=2-j
    a.barh(pos,s['drop'],height=.46,color=cols[j])
    a.text(s['drop']+1,pos,f"{s['drop']:.1f}%",va='center')
    f=r['forecast']
    val=[f[m]['pct']['slotsAll']for m in ['a','v','j','pair']]
    b.bar(np.arange(4)+(j-1)*.246,val,.223,color=cols[j])
    fig.text(.045+j*.168,.837,'■  '+name,color=cols[j])
a.set_yticks([2,1,0],['Qwen','GLM','Llama']);a.set_xlim(0,110);a.set_xticks(np.arange(0,101,20))
a.set_title('去掉逐片配合后，末端交互均方降幅 (%)',loc='left',fontsize=11,pad=12)
b.set_title('从嵌入、hs[8]、hs[14] 联合预测的减误率 (%)',loc='left',fontsize=11,pad=12)
b.set_xticks(range(4),['逐片选择','逐片内容','局部乘积','两物交互差']);b.axhline(0,c='#667883',lw=.8)
for ax,axis in zip(axes,['x','y']):
    ax.set_axisbelow(True);ax.grid(axis=axis,color='#dae4ea')
    ax.tick_params(length=0,pad=6)
    for s in ax.spines.values():s.set_visible(False)
fig.text(.04,.057,'左图为十一色 55 个分差的四格交互，不能解释为答对率。右图前三项对照训练常数，最后一项对照零差，负值表示预测更差。',fontsize=9)
fig.savefig(R/'paths.png')
