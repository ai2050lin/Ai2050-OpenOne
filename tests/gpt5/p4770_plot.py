"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4770_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4770')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'



q=read(R/'summary.json');x=read(release/'cross.json')
fig,ax=plt.subplots(1,2,figsize=(13.2,5.8),dpi=125)
fig.subplots_adjust(left=.10,right=.95,top=.71,bottom=.21,wspace=.64)
fig.text(.04,.90,'换一个输出词，八个神经元还在帮助模型识别城市吗？',size=19,weight='bold')
fig.text(.04,.818,'Llama-3.1-8B    /    B31   ·   正值表示自然激活使城市标签相对国家标签得分更高。横线为按名称重采的 95% 区间。',size=11)
for a,labels,title,f in [
(ax[0],['city / country','近义标签','城市答 A','城市答 B'],'01   固定八单元  ·  160 个留出名称',lambda c:[q[k][c]['effect']['off']for k in ('plain','alias','AB','BA')]),
(ax[1],['city / country','municipality / country','city / nation','municipality / nation'],'02   单元 11873  ·  另 64 名称探索补测',lambda c:[x[c][k.replace(' / ',' vs ')]['effect']['u11873']for k in ['city / country','municipality / country','city / nation','municipality / nation']])]:
    a.set_title(title,loc='left',size=12,pad=16);a.set_xlim(-.27,3.58);a.axvline(0,color='#92a9b9',lw=.9)
    a.set_yticks(range(4),labels);a.set_ylim(3.42,-.45);a.tick_params(length=0,pad=4,colors=ink)
    a.set_xticks([0,1,2,3]);a.set_xlabel('原样分差 − 关闭后分差  (logit)',labelpad=8)
    for c,col,b in [('city',teal,-.155),('country',orange,.155)]:
        for j,(v,lo,hi)in enumerate(f(c)):
            h=j+b
            a.barh(h,v,height=.215,color=col,alpha=.82)
            a.plot([lo,hi],[h,h],lw=2,color=ink);a.scatter(v,h,s=20,color=col,edgecolor='white',linewidth=.5,zorder=3)
            a.text(max(hi,0)+.08,h,f'{v:+.3f}',va='center',size=9,color=col,weight='bold')
fig.text(.04,.054,'●  城市题',color=teal,weight='bold');fig.text(.135,.054,'●  国家题',color=orange,weight='bold')
fig.text(.25,.054,'直接答词时，关闭八单元使 70/320 道城市题翻到 country。近义词和答码共 1,920 题无首选变化。')
fig.savefig(R/'roles.png')
