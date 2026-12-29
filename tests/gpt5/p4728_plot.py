"""Offline scientific figures for the local Phase 4728 report."""
from p4728_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4728')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':120})
model=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#08776f','#b85621','#435aa4','#859aad']
def graph(name,title,caption,fn):
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for i,(a,t) in enumerate(zip(axes,MODELS)):
        a.set_title(model[i],fontsize=11,pad=9)
        a.grid(axis='y',color='#dfe7ea',lw=.65);a.set_axisbelow(True);a.tick_params(labelsize=8)
        fn(i,a,R/t)
    fig.subplots_adjust(left=.06,right=.985,top=.775,bottom=.22,wspace=.28)
    fig.text(.03,.92,title,fontsize=14,weight='bold')
    fig.text(.03,.043,caption,fontsize=9)
    fig.savefig(R/(name+'.png'));plt.close(fig)
def gains(i,a,d):
    h=read(d/'score.json')['reported']['H']['rms']
    late=read(d/'late.json')['reported']['H']['orient']
    p=[100*(1-(h[k]/h['constant'])**2)for k in ['h0','h8','h14']]+[late[0]*100]
    a.axhline(0,color=pal[3],lw=.8)
    a.bar(range(4),p,color=[pal[2]]*3+[pal[0]],width=.56)
    for j,v in enumerate(p):a.text(j,v+(2 if v>=0 else -3),f'{v:+.1f}%',ha='center',va='bottom'if v>=0 else 'top',fontsize=9)
    a.set_xticks(range(4),['词嵌入','hs8','hs14','实测写入'])
    a.set_ylim(min(-20,min(p)-10),max(95,max(p)+12))
    if not i:a.set_ylabel('相对均值的平方误差下降（%）')
def aliases(i,a,d):
    m=read(d/'alias.json')['reported']
    for j,k in enumerate(['same_clean','cross_clean']):
        v=np.array([m[k]['cos'][u]for u in ['pool0','pool8','pool14','fixed','random']])
        a.errorbar(np.arange(5)+.12*(2*j-1),v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='o',capsize=3,color=pal[j],label=['同属 194 对','异属 174 对'][j])
    a.axhline(0,color=pal[3],lw=.8);a.set_xticks(range(5),['嵌入','hs8','hs14','固定轴','随机轴']);a.set_ylim(-.09,.69)
    if not i:a.legend(loc='upper left',frameon=False,fontsize=8);a.set_ylabel('学名与俗名差异的余弦')
def role(i,a,d):
    m=read(d/'score.json')['reported']
    for j,k in enumerate(['same','cross']):
        z=m['role_'+k];v=np.array([z['mean'][0][1],z['naturalLoss'][0],z['mean'][0][3]])
        a.errorbar(np.arange(3)+.12*(2*j-1),v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='o',capsize=3,color=pal[j],label=['同属','异属'][j])
    a.axhline(0,color=pal[3],lw=.8);a.set_xticks(range(3),['来源差损失','分差投影损失','属性组间项']);a.set_xlim(-.45,2.5)
    if not i:a.legend(frameon=False,fontsize=8)
def matrix():
    d=R/'qwen'
    truth=np.load(d/'target0.npz')['H']
    early=np.load(d/'forecast.npz')['h14_H']
    late=np.load(d/'privileged0.npy')
    fig,axes=plt.subplots(2,3,figsize=(9,5.5));labels=['季原','季垂','色原','色垂']
    for row,j in enumerate([0,2]):
        for col,H in enumerate([truth[j,0,0,0],early[j,0,0,0],late[j,0]]):
            a=axes[row,col]
            im=a.imshow(H,cmap='RdBu_r',vmin=-.55,vmax=.55)
            for ix in range(4):
                for iy in range(4):
                    u=H[ix,iy]
                    a.text(iy,ix,f'{u:.2f}',ha='center',va='center',color='white'if abs(u)>.33 else '#122138',fontsize=8)
            a.set_xticks(range(4),labels,fontsize=8);a.set_yticks(range(4),labels,fontsize=8)
            if not row:a.set_title(['实际干预','hs14 封存预测','已知深层方向'][col],fontsize=10)
            if not col:a.set_ylabel(['同属参照 B','异属参照 D'][row])
    fig.subplots_adjust(left=.07,right=.98,top=.83,bottom=.12,wspace=.1,hspace=.26)
    fig.text(.045,.93,'固定 Stylocline micropoides，换同色参照后的响应矩阵',fontsize=13,weight='bold')
    fig.text(.045,.025,'Qwen 学名花色问 · 对角线是归一化响应能量，非对角线是有符号内积。季 / 色指两组探针的来源。',fontsize=8.8)
    fig.savefig(R/'example.png');plt.close(fig)
graph('forecast','未见物种的功能矩阵能提前预测到哪一步？','128 个四株组 · 蓝色使用浅层信息。绿色为补充诊断，用到当前物种倒数第四块的实际写入方向，不能算作提前预测。',gains)
graph('aliases','没有共同词片时，学名与俗名的差异方向是否对齐？','前三列是物名平均状态，后两列是自然状态下等幅干预的有符号响应。误差线按四株组重抽，固定方向须与随机方向比较。',aliases)
graph('roles','固定目标，轮换同属与异属参照','学名新问法 · 第 1、2 项分别为倒数第二块 MLP 钳制和消差的影响，第 3 项为花季源属性组间分量。三项分母不同。',role)
matrix()
