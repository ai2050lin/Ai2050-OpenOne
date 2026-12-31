from p4798_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4798')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

r=read(R/'stats.json');m=read(R/'contrast.json');s=r['summary']
fig=plt.figure(figsize=(13,6),dpi=165)
fig.text(.043,.91,'GLM 果皮与果肉  /  从注意力分配到完整答色',weight='bold',fontsize=18)
fig.text(.043,.849,'P4798     主检 19 组，每组一对皮肉问题。损伤统计为异色材料 66 对，含重复物体及旧材料。',fontsize=11)
a,b,c=[fig.add_axes([left,.255,.225,.45])for left in [.096,.421,.758]]
blue='#246ca1';teal='#147c71';rust='#b25030';gray='#798a9c'
def draw(ax,title,labels,vals,lim,fmt,colors):
    ax.tick_params(length=0,pad=5);ax.set_axisbelow(True);ax.grid(axis='x',color='#e3e9ed')
    ax.barh(np.arange(len(vals)),vals,color=colors,height=.59)
    ax.set_yticks(np.arange(len(vals)),labels);ax.invert_yaxis();ax.set_xlim(0,lim)
    ax.set_title(title,loc='left',pad=18,fontsize=12)
    for i,x in enumerate(vals):ax.text(x+.024*lim,i,format(x,fmt),va='center')
    ax.axvline(0,color='#9cabb8',lw=.8)
draw(a,'01   名段与背景反向比例',['旧 H15','旧 H6','新 H15','新 H6'],[35/38,16/38,12/19,16/19],1.21,'.1%',[gray,gray,blue,teal])
a.set_xticks([0,.25,.5,.75,1.],['0','25%','50%','75%','100%'])
a.set_xlabel('上轮 38 组含重复，本轮 19 组',labelpad=10)
v=[s['primary']['arms'][k]['mad']for k in ['C15','C6']]+m['primaryC']['mad']
draw(b,'02   互换背景内容的分差变化',['原幅 H15','原幅 H6','等幅 H15','等幅 H6'],v,max(v)*1.4,'.4f',[blue,teal,blue,teal])
b.set_xticks([0,.005,.010,.015]);b.set_xlabel('平均绝对变化（logit）',labelpad=10)
draw(c,'03   消融后失去正确答色',['B36 群','B38 群','两群联合','活跃对照'],[132-s['distinct']['arms'][k]['held']for k in ['deep36','deep38','ablate','active']],16,'d',[blue,teal,rust,gray])
c.set_xlabel('132 条答色，包含含混和复合色',labelpad=10)
fig.text(.043,.06,'反例    32 单元消融损伤 13 条，换入另一部位的乘积也能救回 10 条。两头受损的 10 条中，回填这 32 个原值救回 0 条。',fontsize=11)
fig.savefig(R/'route.png')
