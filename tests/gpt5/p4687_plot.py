"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4687_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4687_fonts'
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

joint=read(B/'joint.json')
stat=[read(B/f'{tag}_stats.json') for tag in models]
spl=[read(B/f'{tag}_segments.json')for tag in models]
def hbars(a,labels,data,tints,high):
    x,lo,hi,_=np.array(data).T
    y=np.arange(len(x))
    a.barh(y,x,color=tints,height=.55)
    a.errorbar(x,y,xerr=[x-lo,hi-x],fmt='none',color='#1d3445',capsize=3,lw=1.2)
    a.set(yticks=y,yticklabels=labels,xlim=[0,high])
    a.invert_yaxis()
    for j,v in enumerate(hi):a.text(v+.015*high,j,f'{x[j]:.2f}',va='center')
    a.tick_params(axis='y',length=0)
    a.grid(axis='x',alpha=.13)
f,axs=panel('同一个部位切换方向，哪段上下文改变了它的作用？','越长表示交换该段以后，固定方向对十一色的影响变化越大。横线为按接收物体重抽的 95% 区间。',5.7)
f.subplots_adjust(left=.133,wspace=.47)
for a,r,d in zip(axs,stat,spl):
    hbars(a,['整个前缀 K/V','末四位提问状态','仅物名 K/V','仅后续固定词 K/V','仅物名 K','仅物名 V'],
        [r['all']['KV'],r['all']['H'],*[d['all'][k]for k in ['name','post','nameK','nameV']]], [blue,blue,green,green,gray,gray],2.5)
    a.axhline(1.5,ls=':',color=gray)
    a.set_xlabel('操作效应之差的均方根（分数单位）')
save(f,'map','蓝色为主试，绿色与灰色为事后定位。各行是独立替换，不能相加。每物体两问法、两个方向，Qwen 64 物，GLM 63 物。')
f,axs=panel('换成另一个名字之后，还能保留多少原来的作用？','正值表示异名比错物更接近原物。比较前排除两个标注色，并将剩余颜色重新中心化。',5.2)
f.subplots_adjust(left=.15,wspace=.53)
for a,tag,r in zip(axs,models,stat):
    c=[r['KV_color_alias']['exclude'],read(B/f'{tag}_identity.json')['disjoint']['1'],r['H_color_alias']['exclude'],read(B/f'{tag}_identity.json')['disjoint']['0']]
    for i,(v,l,u,n)in enumerate(c):
        a.errorbar(v,i,xerr=[[v-l],[u-v]],color=green if i<2 else purple,fmt='o',lw=2,ms=7,capsize=5)
        a.text(v,i-.23,f'{v:+.3f}',ha='center')
    a.set(yticks=range(4),yticklabels=['前缀 · 24 物','无共同词元 · 18 物','末四位 · 24 物','无共同词元 · 18 物'],ylim=(3.5,-.6),xlim=(-.2,.82))
    a.axvline(0,ls='--',color=gray)
    a.axhline(1.5,ls=':',color=gray)
    a.set_xlabel('错物距离减去异名距离')
save(f,'alias','错物与异名等长，且内外典型色与原物相同。无共同词元为事后排除物名词元重叠。未控制品种、词频或类别相近性。')
f,axs=panel('换问法、换物体，能提前算出多大的变化？','柱高为扣除问法和方向均值后，相对零残差预测的误差下降。低于零表示更差。',5.25)
for a,r in zip(axs,stat):
    y=np.arange(4)
    p=r['prediction']['1']
    for j,(key,label,tint)in enumerate([('0','嵌入',gray),('8','hs[8]',blue),('14','hs[14]',green)]):
        x,l,u,_=np.array(p[key]['gain']).T
        a.bar(y+.235*(j-1),x,width=.22,color=tint,label=label)
        a.errorbar(y+.235*(j-1),x,yerr=[x-l,u-x],fmt='none',color='#203747',capsize=2,lw=1)
    a.set(xticks=y,xticklabels=['原物响应','前缀交互','提问交互','十一色分数'])
    a.axhline(0,color=gray,lw=.8)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(ncol=3,loc='upper left',frameon=False)
    a.margins(y=.28)
save(f,'prediction','仅用开发物体第一种问法训练，第二种问法评价。均值只在计算个体误差时扣除。完整赢家与第三色另行评分。')

f,axs=panel('秋葵 · 明明白色已超过绿色，为什么还是没赢？','原物 whole raw okra pod，等长错物 whole fresh tomatillo。所有行都施加同一个“外侧转内侧”方向。',5.4)
for a,tag in zip(axs,models):
    z=np.load(B/tag[0]/'arms.npz')
    keys=['0001','0011','1001','0101','1101']
    ind=np.arange(5)
    w=np.array([z[k][212]for k in keys])
    for j,label,c in [(4,'绿',green),(9,'白',blue),(8,'红',rust)]:
        a.scatter(w[:,j],ind,s=60,c=c,label=label,zorder=3)
    for j,x in enumerate(w):
        a.plot([min(x[[4,9,8]]),max(x[[4,9,8]])],[j,j],color='#c9d6df')
        a.text(max(x[[4,9,8]])+.4,j,['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄'][x.argmax()]+'胜',va='center',fontsize=9)
    a.set(yticks=ind,yticklabels=['保留原物','换末四位','只换 K','只换 V','换 K/V'],ylim=(4.5,-1.3),xlim=(5,20))
    a.legend(ncol=3,loc='upper left',frameon=False)
    a.set_xlabel('颜色分数，越大越靠前')
save(f,'okra','每色聚合大小写和空格变体。图只画三色，赢家取全部十一色。蓝点代表白色分数。Qwen 只换 V 时红色胜出。')
f,axs=panel('能答对两个部位，和能提前预测第三色，是两道关','左图要求同一问法下两个模型均答对两个部位。右图为留出新问法，排除标注两色后预测最强竞争色。',5.1)
a,b=axs
a.set_title('双模型共同答对的异色物体')
b.set_title('第三色命中率')
for ax,labels,groups,choices,tints in [(a,['内外 · 47 物','具体部位 · 59 组'],[joint['main']['0diff'],joint['screen']['0diff']],['any','stable'],[gray,green]),
        (b,['Qwen · 94 题','GLM · 92 题'],[s['prediction']['1']for s in stat],['base','0','8','14'],[gray,purple,blue,green])]:
    for j,(c,col) in enumerate(zip(choices,tints)):
        x=np.arange(2)+(j+(.5-len(choices)/2))*.195
        den=[g['total'] if ax==a else g['n'][1]for g in groups]
        num=[len(g['both'][c])if ax==a else g[c]['third'][0]for g in groups]
        bars=ax.bar(x,np.array(num)/den,width=.17,color=col,label={'any':'至少一问法','stable':'两问法','base':'模板','0':'嵌入','8':'hs8','14':'hs14'}[c])
        ax.bar_label(bars,labels=list(map(str,num)),padding=2)
    ax.set(xticks=[0,1],xticklabels=labels,ylim=(0,.62))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=len(choices),fontsize=9,loc='upper center',frameon=False)
save(f,'coverage','柱顶为命中数。左右材料与分母不同。具体部位问答只筛选材料，未参加内外切换干预。')

