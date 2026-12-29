from p4727_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4727')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
models=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#087a7d','#bf5b25','#4f67aa','#8da1b1','#9f365c']
data=[read(R/t/'score.json')for t in MODELS]
def render(name,title,note,plot,h=3.78):
    fig,axes=plt.subplots(1,3,figsize=(11.8,h))
    for i,(a,t,row) in enumerate(zip(axes,MODELS,data)):
        a.axhline(0,lw=.75,color=pal[3])
        a.set_title(models[i],fontsize=11,pad=9)
        a.grid(axis='y',color='#e4e9ef',lw=.65);a.set_axisbelow(True)
        a.tick_params(labelsize=8)
        plot(i,a,t,row['fresh']['latin'],row)
        if i==0:a.legend(frameon=False,fontsize=8,loc='best')
    fig.subplots_adjust(left=.055,right=.986,top=.78,bottom=.235,wspace=.23)
    fig.text(.03,.92,title,fontsize=14,weight='bold')
    fig.text(.03,.05,note,fontsize=9)
    fig.savefig(R/(name+'.png'));plt.close(fig)
def rotation(i,a,t,x,r):
    spin=read(R/t/'diagnostic.json')['rotation']['other']
    deg=np.arange(181);theta=deg*np.pi/90
    for j,k in enumerate(['S','C']):
        obj=spin[k];u,v=obj['spin']
        a.plot(deg,u*np.cos(theta)+v*np.sin(theta),color=pal[j],label=['花季源','花色源'][j])
        a.scatter([0,45],[u,obj['actual45']],color=pal[j],edgecolors='white',zorder=3)
    a.set_xticks(range(0,181,45),[str(z)+'°'for z in range(0,181,45)])
    a.set_xlim(-6,180)
    if not i:a.set_ylabel('增益差  Δg')
def effects(i,a,t,x,r):
    for j,group in enumerate(['old','fresh']):
        y=np.array(r[group]['latin']['test']);u=np.arange(3)+.13*(2*j-1)
        a.errorbar(u,y[:,0],yerr=[y[:,0]-y[:,1],y[:,2]-y[:,0]],fmt='o',color=pal[j],capsize=3,label=['同属 122 对','异属 128 对'][j])
    a.set_xticks(range(3),['来源总差','轴转向','换平面']);a.set_xlim(-.5,2.5)
def paths(i,a,t,x,r):
    start=29 if i==2 else 37
    for j,k in enumerate(['S','T']):
        y=np.array(x['dynamics'][k]['shap']);u=np.arange(3)+.13*(2*j-1)
        a.errorbar(u,y[:,0],yerr=[y[:,0]-y[:,1],y[:,2]-y[:,0]],fmt='o',color=pal[j],capsize=3,label=['花季源 Δg','来源总差 T'][j])
    a.set_xticks(range(3),[f'B{start} 注意力',f'B{start+1} MLP',f'B{start+2} MLP']);a.set_xlim(-.5,2.5)
def truth(i,a,t,x,r):
    c=read(R/t/'case71.json')
    for j in range(4):
        y=[o['difference']for o in c['cases'][4*j:4*j+4]]
        a.plot(range(4),y,color=pal[j//2],marker=['o','s'][j%2],linestyle=['-','--'][j%2],label=['白花学名','白花俗名','黄花学名','黄花俗名'][j])
    a.set_xticks(range(4),['花色','花的颜色','花瓣','花朵'])
    if not i:a.set_ylabel('白 − 黄  logit')
def split(i,a,t,x,r):
    for j,k in enumerate(['latin','alias']):
        y=np.array(r['fresh'][k]['natural']['projectionLost'])
        u=np.arange(8)+.12*(2*j-1)
        a.errorbar(u,y[:,0],yerr=[y[:,0]-y[:,1],y[:,2]-y[:,0]],fmt='.',color=pal[j],capsize=2,label=['学名','俗名'][j])
    a.set_xticks(range(8),[str((28 if i==2 else 36)+j//2)+('A'if j%2==0 else 'M')for j in range(8)],rotation=30)
render('planes','换一个方向，还是换了整张平面？','学名首问 · 最近正交映射下的对称分解 · 误差线为按配对重抽 2 万次的三项校正区间。分量受对齐约定影响。',effects)
render('rotation','同一平面转 45°，上下文增益可以换符号','异属 128 对学名 · 点为正负干预实测，曲线为二次型外推。只检验了 0° 和 45°，其余角度不当作实测。',rotation)
render('joint','从三处全钳制逐一放回，谁促进，谁抵消？','异属 128 对学名 · 八格联合干预，六种放回顺序取均值 · 误差线按三项校正。零线表示平均边际贡献为零。',paths)
render('example','第 71 对换问法后，白花与黄花还能分开吗？','白花应在零线上，黄花应在零线下。此图只画白黄两词的竞争，正式判定要求在十一色中胜出。',truth)
render('individual','去掉两株的写入差，原本的颜色差距会怎样？','异属 128 对 · A 注意力，M 前馈网络。正值表示沿原分差方向损失，负值表示增强。误差线按八项校正。',split)
