"""Rebuild standalone research figures from the local reports and score arrays."""
from p4664_analyze import *
import os
check_write(B,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4664_mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'text.color':'#122f44','axes.labelcolor':'#122f44','xtick.color':'#122f44','ytick.color':'#122f44'})
cmap=LinearSegmentedColormap.from_list('score',['#cf532b','#fff3e8','#f3f7fa','#a8dedb','#087679'],N=512)
def tile(ax,x,rows,cols,low=-15,hi=55,annot=True):
    ax.imshow(x,aspect='auto',cmap=cmap,norm=TwoSlopeNorm(0,low,hi),interpolation='nearest')
    ax.set_yticks(range(len(rows)),rows)
    ax.set_xticks(range(len(cols)),cols)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    if annot:
        for (i,j),v in np.ndenumerate(x):
            ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>hi*.75 or v<low*.78 else '#122f44',fontsize=10)
def title(f,t,note):
    f.text(.04,.946,t,weight='bold',size=17)
    f.text(.04,.891,note,size=11,color='#45677c')
def save(f,name):
    f.savefig(B/(name+'.png'),dpi=128,bbox_inches='tight',pad_inches=.23)
    plt.close(f)
tags=['qwen','glm']
names=['Qwen3-14B','GLM4-9B']
roles_cn=['换行','Its','usual','color','is','完整物名']
R=[read(B/(tag+'_report.json'))['usual']for tag in tags]
f=plt.figure(figsize=(11.6,6.7))
title(f,'哪个位置能修复颜色判断？','P4664    固定 B8–12 物名 V 扰动   /   38 个物体 × 2 种名称   /   值为原始误差的百分比，负数表示反向作用')
for i,r in enumerate(R):
    x=.132+.485*i
    f.text(x,.809,names[i]+'    ·    hs[14] 位置干预',weight='bold')
    tile(f.add_axes([x,.54,.387,.192]),np.array([[r['slots'][k][h][0] for k in roles]for h in ['single','leave_bad','shapley']])*100,
         ['仅恢复此处','仅此处留损','平均贡献'] if not i else ['']*3,roles_cn)
    f.text(x,.419,names[i]+'    ·    后续物名 K/V 重读的平均贡献',weight='bold')
    tile(f.add_axes([x,.214,.387,.136]),np.array([[u[0]for u in v['shapley']] for v in r['read']])*100,
         ['问句受扰','问句恢复'] if not i else ['']*2,['B'+k for k in windows],-5,21)
f.text(.04,.115,'仅此处留损表示其余位置均恢复后的剩余误差。平均贡献按所有恢复顺序分摊，两个表分别用各自的色阶。',size=10)
f.text(.04,.059,'后续重读保持 hs[14] 物名受扰，在指定层段换回天然 K/V。误差按十一色中目标对其余十色的分差 RMS 计算。',size=10)
save(f,'positions')
f=plt.figure(figsize=(12,11.5))
f.text(.04,.966,'同一套计算在不同物体上的分工',weight='bold',size=17)
f.text(.04,.932,'每行合并两种名称。左六列分摊 hs[14] 的恢复量，右四列分摊问句受扰时重读的增益。单位为各物体基准误差的百分比。')
for i,tag in enumerate(tags):
    z=np.load(B/(tag[0]+'1')/'scores.npz')
    def err(x):
        v=x.astype(float).reshape(len(x),2,2,38,11)[:,:,1]
        return rms(marg(v-z['pos'][63].reshape(2,2,38,11)[:,1],np.array([o['gold'] for o in objects]))).mean(1)
    e=err(z['pos'])
    x=np.r_[shaps(e,6),shaps(err(z['route'][0]),4)]*100/e[0]
    ax=f.add_axes([.105+.457*i,.08,.413,.77])
    tile(ax,x.T,[o['names'][1] if not i else '' for o in objects],roles_cn[:5]+['物名','14–19','20–25','26–31','32–39'],-40,75,False)
    ax.tick_params(axis='both',labelsize=9)
    ax.axvline(5.5,lw=2.2,c='#122f44')
    for j in range(1,37,2):ax.axhline(j+.5,lw=.7,c='white')
    ax.set_title(names[i],pad=30,weight='bold')
f.colorbar(ax.images[0],cax=f.add_axes([.26,.04,.5,.013]),orientation='horizontal',ticks=[-40,-20,0,25,50,75],extend='both')
save(f,'objects')
