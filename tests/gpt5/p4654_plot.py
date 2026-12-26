from p4654_audit import *
import os
check_write(B,32<<20)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4654_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'text.color':'#183849','xtick.color':'#3c5362','ytick.color':'#3c5362','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
inks=['#037d78','#7156a7']
def draw():
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.6))
    fig.set_facecolor('#f4f7fa')
    fig.subplots_adjust(left=.075,right=.97,bottom=.12,top=.843,wspace=.195,hspace=.39)
    fig.text(.038,.934,'同一物名，换一种问法会改变什么？',fontsize=21,weight='bold')
    fig.text(.038,.888,'只教原问 rice 变蓝。另两条新组合分别保留原前缀或原问尾。B、C 按 13 个物体组等权统计。',fontsize=11)
    for k,name in enumerate(['Qwen3-14B','GLM-4-9B']):fig.text(.72+.135*k,.94,'●  '+name,color=inks[k],weight='bold')
    for ax,title in zip(axes.flat,['A   大米的四种问法   /   蓝色领先最强对手的分数','B   换问法对蓝色增益的影响   /   平均绝对值','C   首层物名反传方向   /   与原方向的余弦','D   外接 hs8 读出   /   14 对中通过双向保护']):
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=12,color='#163a48')
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e4ebef');ax.tick_params(length=0,pad=6)
    a,b,c,d=axes.flat
    for ax,lab,ylim,yt in [(a,['原问','换问尾','换前缀','都换'],(-1.5,.55),[-1.2,-.8,-.4,0,.4]),(b,['前缀','问尾','交互'],(0,2.24),[0,.5,1,1.5,2]),(c,['换前缀','换问尾','都换'],(0,1),[0,.25,.5,.75,1]),(d,['统一强度','浅层预报','沿用同前缀分数','事后上限'],(0,15),[0,4,8,12,14])]:
        ax.set(xticks=np.arange(len(lab)),xticklabels=lab,ylim=ylim,yticks=yt)
    a.axhline(0,color='#678395',lw=1)
    def bars(ax,vs,i):
        for j,v in enumerate(vs):
            x=j+(i-.5)*.38
            ax.bar(x,v,width=.34,color=inks[i],alpha=.48 if ax==d and j==3 else .95)
            label=str(v)if ax==d else ('%.3f'%v if ax==a else '%.2f'%v)
            ax.text(x,v+(ax.get_ylim()[1]-ax.get_ylim()[0])*(.025 if v>=0 else -.075),label,ha='center',color=inks[i],fontsize=10)
    for i,t in enumerate(tags):
        def get(k):return read(B/(t+'_'+k+'.json'))
        vals=[float(o['end'])for o in csv.DictReader((B/(t+'_cells.csv')).open(encoding='utf-8-sig'))if o['name']=='rice'and o['role']=='A']
        bars(a,vals,i)
        bars(b,[get('audit')['contrast']['gain']['absolute'][k][0]for k in ('prefix','tail','mixed')],i)
        bars(c,[get('paths')['natural'][k]['Dname'][0]for k in ('prefix','tail','both')],i)
        v=get('interval');bars(d,[v['constant']['pair'],v['h8']['pair'],v['prefix']['pair'],v['oracle']['newPair']],i)
    fig.text(.038,.042,'D 只看两条新增问法。外接读出用物名范围、分组中心与蓝色调分，浅色柱使用全部答案。实际参数更新的四问双向保护均为 0/14。',fontsize=10)
    fig.savefig(B/'results.png',dpi=120);plt.close(fig)
if __name__=='__main__':draw()
