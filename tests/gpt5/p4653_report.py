"""P4653 publication plots. All plotted values are also available in the adjacent tables."""
from p4653_geometry import *
check_write(B,40<<20)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4653_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'text.color':'#153745','xtick.color':'#3c5362','ytick.color':'#3c5362','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
inks=['#007f82','#7156a7']
models=['Qwen3-14B','GLM-4-9B']
def draw():
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.1))
    fig.set_facecolor('#f5f8fa')
    fig.subplots_adjust(left=.075,right=.98,bottom=.113,top=.84,wspace=.20,hspace=.39)
    fig.text(.035,.938,'从 rice 找到「大米」，再让三个名字一起改色',fontsize=20,weight='bold')
    fig.text(.035,.894,'同色检索按物名段计算。实际学习只教一句英文。最后一格借用外部读出，单独检验可利用的空间。',fontsize=11)
    for k,name in enumerate(models):fig.text(.72+.135*k,.945,'●  '+name,color=inks[k],weight='bold')
    for ax,title in zip(axes.flat,['A   同色候选中找到英文名　/ 84 次','B   V 敏感度的方向变化预报　/ 余弦越大越好','C   只教英文后的命中　/ 28 个严格方向','D   通过同色双向保护　/ 14 对']):
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=10,color='#163a48')
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e4ebef');ax.tick_params(length=0,pad=6)
    a,b,c,d=axes.flat
    a.set(xticks=np.arange(6),xticklabels=['嵌入','hs1','hs4','hs8','hs14','hs20'],ylim=(0,99),yticks=[0,21,42,63,84])
    a.axhline(12,color='#9a6d31',lw=1,ls='--');a.text(4.94,14,'随机期望 12',ha='right',fontsize=9,color='#9a6d31')
    for ax,m,lab,yt in [(b,.2,['均值','词形','嵌入','hs4','hs8'],[0,.05,.10,.15]),(c,33,['英文原问','英文改写','中文首问','西语首问','三名六问'],[0,7,14,21,28]),(d,16.3,['实际更新','外接嵌入','外接 hs8','hs8 事后上限'],[0,4,8,12,14])]:
        ax.set(xticks=np.arange(len(lab)),xticklabels=lab,ylim=(0,m),yticks=yt)
    def bars(ax,nums,i):
        for j,num in enumerate(nums):
            x=j+(i-.5)*.39
            ax.bar(x,num,width=.35,color=inks[i],alpha=.48 if ax==d and j==3 else .95)
            ax.text(x,num+ax.get_ylim()[1]*.02,('%.3f'%num).lstrip('0') if ax==b else str(num),ha='center',color=inks[i],fontsize=9)
    for i,t in enumerate(tags):
        def get(key):return read(B/(t+'_'+key+'.json'))
        z=get('geometry')['results']
        y=np.array([z['name%d_0'%k]['accuracy']*84 for k in [0,1,4,8,14,20]])
        a.plot(y,color=inks[i],marker='o' if i==0 else 's',ls='-'if i==0 else '--',lw=2)
        for j,v in enumerate(y):
            upper=bool(i) if j!=1 else not i
            a.text(j,v+(4 if upper else -9),str(round(v)),ha='center',color=inks[i],fontsize=10)
        bars(b,[get('accuracy')[k]['vdelta'][0]for k in ['mean','form','h0','h4','h8']],i)
        arm=get('arms')['arms']['joint']
        bars(c,[arm['strict'][k]for k in ['teach','rewrite','zh','es','all6']],i)
        bars(d,[arm['strictPairs'],get('reader')['self0']['pairs'],get('reader')['self8']['pairs'],get('window')['name8']['possible'][1]],i)
    fig.text(.035,.027,'P4653   |   外接读出使用已知物名段与分组中心。淡色柱逐方向看完全部答案才定强度，仅作几何上限。所有赢家均限于 11 个色组。',fontsize=10)
    fig.savefig(B/'results.png',dpi=125);plt.close(fig)
def tables():
    lines=['# P4653　复算表','区间按 13 个互不重复物体块等权抽样。严格子集仅 10 块，计数作描述。下表比例和余弦均不乘 100。']
    def interval(v):return '%.4f [%.4f, %.4f]'%tuple(v) if v else '缺测'
    for tag,name in zip(tags,models):
        def get(key):return read(B/(tag+'_'+key+'.json'))
        f=get('accuracy');arms=get('arms');turn=read(B/(tag[0]+'3_turn.json'))
        lines.extend(['','## '+name,'','### 更新前后的转向','', '|矩阵或分支|前后余弦|输入份额|下游份额|','|---|---|---|---|'])
        for k in 'WQKV':lines.append('|'+k+'|'+'|'.join(interval(turn[k+'_'+m]) for m in ['cos','input','downstream'])+'|')
        lines+=['','### 封存预测','', '|输入|嵌入变化余弦|V 变化余弦|嵌入转向 MAE|V 转向 MAE|英文首档与颜色同中|中文同中|','|---|---|---|---|---|---|---|']
        for k in ['mean','form','h0','h4','h8']:
            lines.append('|'+k+'|'+'|'.join(interval(f[k][v]) for v in ['gdelta','vdelta','gturn','vturn'])+'|'+ '|'.join(str(round(f[k][v]['firstWho']*38))+'/38'for v in ['en','zh'])+'|')
        lines+=['','方向变化先对各步归一化再相减。转向 MAE 预测前后余弦。无变化且预报不变也算首档命中。','',
            '### 原模型与调分对照','', '|方式|原问|改写|中文首问|西语首问|三名六问|B 改答|C 改答|保护十二问|教学且保护|严双向对|','|---|---|---|---|---|---|---|---|---|---|---|']
        for k,v in arms['arms'].items():
            lines.append('|'+k+'|'+'|'.join(str(v['strict'][m])for m in ['teach','rewrite','zh','es','all6','bChange','cChange','protect','teachProtect'])+'|'+str(v['strictPairs'])+'|')
        lines+=['','B、C 改答按至少一道变化的方向数计。真名与错名均配单学对照。','',
            '中文对齐余弦差，真减错 '+interval(arms['hs8']['gain'])+'。中文净蓝分优势的真减错 '+interval(arms['alignmentEffect']['all'])+'。','',
            '### 事后外接读出，统一强度按校准材料估计','', '|方式|强度|校准可用数|教成|六问|全保|单向合格|双向对|','|---|---|---|---|---|---|---|---|']
        for k,v in get('reader').items():lines.append('|'+k+'|'+'|'.join(str(round(v[m],4))for m in ['level','calValid','teach','full','preserve','exact','pairs'])+'|')
    (B/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':tables();draw()
