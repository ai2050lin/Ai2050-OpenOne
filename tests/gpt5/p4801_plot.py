from p4801_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4801')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})



def get(name):
    return [r for r in csv.DictReader((atlas/(name+'.csv')).open(encoding='utf-8-sig'))if r['panel']=='exact']
from matplotlib.colors import LinearSegmentedColormap
fig,ax=plt.subplots(1,3,figsize=(15.6,7.2),gridspec_kw={'width_ratios':[1,1,1.04]})
fig.subplots_adjust(left=.055,right=.97,top=.775,bottom=.28,wspace=.29)
fig.text(.04,.91,'GLM   |   相同单元群，在不同颜色竞争中做了什么？',fontsize=21,weight='bold')
fig.text(.04,.844,'P4801     /     49 条等长异色水果问答   ·   17 个家族   ·   后验交叉对照   ·   矩阵每一行都在相同的 49 条接收题上消融',fontsize=12)
cmap=LinearSegmentedColormap.from_list('rd',['#154e83','#519aba','#faf9f4','#ec9560','#ad381f'])
grid=get('matrix');mx=max(abs(float(r[k]))for r in grid for k in colors)
for p,h,label in zip(ax,'PI',['P    去掉支持候选群','I    去掉抑制候选群']):
    a=np.array([[float(r[k])for k in colors] for r in grid if r['group']==h])
    im=p.imshow(a,cmap=cmap,vmin=-mx,vmax=mx)
    p.set_xticks(range(11),list(cn));p.set_yticks(range(11),list(cn))
    p.tick_params(length=0);p.set_title(label,loc='left',pad=14,fontsize=13)
    p.set_xlabel('输出颜色');p.set_ylabel('被消融单元群对应色')
    for j in range(11):p.add_patch(plt.Rectangle((j-.48,j-.48),.96,.96,fill=False,edgecolor='#243654',lw=.8))
cb=fig.colorbar(im,cax=fig.add_axes([.085,.167,.505,.018]),orientation='horizontal')
cb.outline.set_visible(False);cb.set_label('相对其他十色的平均分数变化（logit）    蓝色降低 / 橙色升高')
a=ax[2];a.set_title('自然赢家在各层能否读出？',loc='left',pad=14,fontsize=13)
for key,col,lab in [('fit_both','#008776','物名 + 末位，训练集拟合'),('last','#a34325','末位直接投影')]:
    r=[x for x in get('formation')if x['pos']==key]
    a.plot([int(x['L'])for x in r],[int(x['lead'])for x in r],marker='o',markersize=4,color=col,label=lab)
a.axhline(8,color='#8192a3',ls='--',label='发现集均值 8/49')
a.set_ylim(-1,50);a.set_xticks([0,8,14,20,26,30,34,39]);a.grid(axis='y',alpha=.18);a.set_xlabel('进入第几层（0 为词嵌入）');a.set_ylabel('命中题数 / 49');a.legend(frameon=False,fontsize=10)
fig.text(.696,.17,'双头换源   98 次中 1 次跟随供体色',fontsize=12,weight='bold')
fig.text(.696,.122,'同一例换成同色供体也翻到该色。',fontsize=11)
fig.text(.04,.037,'方框标注群组对应的目标色。不同群组可有重叠。前二之外的候选同样可受影响，分数移动不保证改变生成。右图只在原来答对的题目上计算。',fontsize=10)
fig.savefig(R/'competition.png',dpi=165)
