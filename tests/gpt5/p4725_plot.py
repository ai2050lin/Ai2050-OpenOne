"""Standalone local scientific figures."""
from p4725_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4725')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':125})
pal=['#176b78','#b85418','#56609a','#8499aa','#b34159']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
data=[read(R/t/'results.json')['main'] for t in MODELS]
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
fig,axes=create('同一对植物换问花色或花季，哪条路径恢复得更好？','104 对新属学名  ·  按各自答案集评分  ·  正值为 Up 占优，负值为 Gate 占优  ·  单位为恢复率百分点')
for ax,r in zip(axes,data):
    m=np.array(r['R'])
    v=100*np.stack([m[4]-m[2],m[16]-m[15],m[18]-m[17],m[13]-m[12]])
    for i,l in enumerate(['花色','花季']):
        pos=np.arange(4)+.19*(2*i-1)
        ax.bar(pos,v[:,i],.36,color=pal[i],label=l)
    ax.set_xticks(range(4),['原方向','换注意力','换残差','同时换'],fontsize=9)
    ax.axhline(0,c='#456',lw=.9)
    ax.legend(ncol=2,frameon=False,loc='upper center',fontsize=8)
    ax.set_ylim(min(0,v.min())-9,max(0,v.max())+(v.max()-v.min())*.4+10)
save(fig,'branches')
fig,axes=create('分开更换方向来源、接收问题和评分词表','花色减花季的 Up 优势变化  ·  八格平均边际贡献，单位为百分点  ·  物种对重抽，三模型九项同时校正')
for ax,r in zip(axes,data):
    for i,(v,a,b)in enumerate(np.array(r['interval'])[:3]*100):
        ax.errorbar(v,2-i,xerr=[[v-a],[b-v]],fmt='o',capsize=4,color=pal[i])
        ax.text(v,2-i+.16,f'{v:+.1f}',ha='center',fontsize=9)
    ax.axvline(0,c='#456',ls='--',lw=.9)
    ax.set_yticks([2,1,0],['来源','接收','评分']);ax.set_ylim(-.45,2.55)
save(fig,'effects')
fig,axes=create('逐层看两路物种差的夹角','实线为写入残差空间之后，虚线为之前  ·  虚竖线为干预块  ·  负余弦表示两路部分抵消，正值表示相互加强')
for ax,r in zip(axes,data):
    for j,l in enumerate(['花色','花季']):
        for m,style in zip(['post','pre'],['-','--']):
            v=np.array(r['geo'][m])[:,j]
            ax.plot(v,style,c=pal[j],lw=1.6 if m=='post'else 1,label=l if m=='post'else None)
    ax.axvline(len(v)-4,c='#456',ls=':',lw=1);ax.axhline(0,c='#456',lw=.9);ax.legend(frameon=False,fontsize=8)
    ax.set_xlabel('块编号 B')
save(fig,'cosines')
fig,axes=create('能否提前预报同属两株植物的差异？','十一色 55 项自然分差的均方根误差，越低越好  ·  两物均值与各自偏离分别计分  ·  固定均值预报的个体差为零')
for ax,tg,r in zip(axes,MODELS,data):
    x=read(R/tg/'diagnostics.json')['split']
    for k,l in enumerate(['共同','个体']):
        ax.plot([x[m][k]for m in ['fixed','lex','h0','h8','h14']],'-o',color=pal[k],label=l)
    ax.set_xticks(range(5),['均值','词形','嵌入','hs8','hs14'])
    ax.set_ylim(bottom=0);ax.legend(frameon=False,fontsize=8,ncol=2)
save(fig,'early')
fig,axes=create('真实翻转中，有多少次能提前找到？','每模型 1,664 个干预端点  ·  后两栏事后分别提供真实自然起点或干预增量，只用于定位误差  ·  柱内为命中数 / 实际翻转数')
for ax,r in zip(axes,data):
    a=r['pred'][0]['h14'];mm=[a[k]for k in ['flip','oracleStart','oracleStep']]
    rect=ax.bar(range(3),[m['recall']*100 for m in mm],color=pal[:3],width=.62)
    ax.bar_label(rect,labels=[str(m['tp'])+'/'+str(m['actual'])for m in mm],padding=3,fontsize=9)
    ax.set_xticks(range(3),['独立预报','给起点','给增量']);ax.set_ylim(0,108);ax.set_ylabel('召回率 %')
save(fig,'flips')
y=np.load(R/'qwen/scores.npy')[:,168,0,0,0,:11]
idx=[0,1,2,4,6,12,13]
fig,ax=plt.subplots(figsize=(8.8,2.85))
v=y[idx,8]-y[idx,9]
bars=ax.bar(range(len(v)),v,color=[pal[4] if b>0 else pal[2]for b in v],width=.62)
ax.bar_label(bars,fmt='%+.4f',padding=3,fontsize=9)
ax.set_xticks(range(7),['自然','消差','加 Gate','加 Up','两路原量','花季 Gate','花季 Up'])
ax.set_title('Kokia cookei  ·  Qwen 的红减白分差',pad=10);ax.axhline(0,c='#345',lw=.9);ax.set_ylim(-.054,.021)
fig.tight_layout();fig.savefig(R/'example.png');plt.close(fig)
fig,axes=create('相似的写入角度，为什么会得到相反的花季响应？','104 对新属学名  ·  输出抵消指数 × 100  ·  正值为抵消，负值为加强  ·  前三项相加与实测相差不到 0.3 点')
for ax,tg in zip(axes,MODELS):
    a=read(R/tg/'metric_fresh_n.json')[1]
    v=[a[k]*100 for k in ['isotropic','gain','cross','actual']]
    bars=ax.bar(range(4),v,color=[pal[3],pal[1],pal[2],pal[0]],width=.65)
    ax.bar_label(bars,fmt='%+.1f',padding=3,fontsize=9)
    ax.set_xticks(range(4),['等增益','增益差','交叉项','实测'])
    ax.set_ylim(-35,37);ax.axhline(0,c='#456',lw=.9)
save(fig,'metric')
