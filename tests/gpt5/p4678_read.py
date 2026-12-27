"""Scientific atlas. Common layer axes, untranslated native indices in trace.npz."""
from p4678_metrics import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4678_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
pal=['#19787a','#aa5523','#765899','#3162b3']
fig,axes=plt.subplots(1,2,figsize=(10.6,4.4))
fig.subplots_adjust(top=.78,left=.072,right=.975,bottom=.26,wspace=.2)
fig.text(.054,.91,'同一部位方向，能否从单条新句式中读出？',fontsize=16,weight='bold')
for tag,ax,label in zip(models,axes,['Qwen3-14B','GLM-4-9B']):
    tr=np.load(B/(tag[0]+'t')/'last.npy',mmap_mode='r')
    te=np.load(B/(tag[0]+'s')/'last.npy',mmap_mode='r')
    d=np.load(U/(tag[0]+'t')/'operations.npz')['direct'].astype(float)
    values=[]
    for k in range(41):
        anchor=(tr[k,:768]@d).reshape(-1,8)[:,4:].mean()
        projection=(te[k,:640]@d).reshape(-1,4)
        hit=((projection-anchor)*np.array([-1,1,-1,1])>0)
        paired=projection[:,1::2]-projection[:,::2]
        values.append([k,anchor/(d@d),hit[:,:2].mean(),hit[:,2:].mean(),(paired>0).mean(),paired.mean()/(d@d)])
    arr=np.array(values)
    print(tag, np.round(arr[[8,14,20,24,26,28,32,40]],4))
    np.savetxt(B/f'{tag}_transfer.csv',arr,delimiter=',',header='hs,train_offset,last_target,first_target,paired_direction,mean_pair_projection',comments='')
    for i,(name,color) in enumerate(zip(['目标在后','目标在前','成对比较'],[pal[2],pal[3],pal[1]])):
        ax.plot(arr[1:,0],arr[1:,i+2]*100,color=color,label=name,ls='--' if i==2 else '-',lw=1.9)
    ax.axvspan(24,28,alpha=.08,color=pal[0])
    ax.axhline(50,color='#778899',ls=':')
    ax.set(title=label,ylim=(0,104),xlim=(1,40),xticks=[1,8,14,20,24,28,34,40],xlabel='句末状态层 hs',ylabel='方向正确率（%）')
    ax.legend(frameon=False,loc='lower right',fontsize=9)
fig.text(.052,.095,'探索性复核    /    固定 P4677 方向。实线每层只用开发集均值作阈值。虚线需同时看到内、外两问。',fontsize=9)
fig.text(.052,.042,'仅用前四词相同的新句式。阴影是主实验的注意力钳制段。此处读取自然状态，未把阈值干预回模型。',fontsize=9)
fig.savefig(B/'transfer.png',dpi=135)
