"""Generate audit tables and two local scientific figures, no network or client assets."""
from p4652_panel import *
import os
cache=ROOT/'tests/gpt5_temp/p4652_mpl'
os.environ['MPLCONFIGDIR']=str(cache)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','font.size':11,'text.color':'#163835','xtick.color':'#335050','ytick.color':'#335050','axes.titlecolor':'#163835'})
tags=['qwen','glm']
titles=['Qwen3-14B','GLM-4-9B']
roles='教学原问 同名改写 真俗名 叶色 同属错物 错物俗名 异科种加词对照 异科零重叠 异科属名对照 仅换问尾'.split()
col=['#126b60','#ba522d']
def load(t,k):return read(B/(t+'_'+k+'.json'))
def fmt(x):
    if x is None:return '—'
    return '%.3f [%.3f, %.3f]'%tuple(x)
def heat():
    fig,ax=plt.subplots(1,2,figsize=(13.6,6.05),dpi=133)
    for i,t in enumerate(tags):
        a=load(t,'grad')
        keys=['E','pooled','W','res','Q','K','V']
        p=ax[i]
        z=np.array([[a[str(r)][k][0] for k in keys]for r in range(10)])
        p.imshow(z,cmap=LinearSegmentedColormap.from_list('gradient',['#fbefe6','#ffffff','#b4dad0','#126056']),vmin=-.5,vmax=1,aspect='auto')
        for (r,c),x in np.ndenumerate(z):
            p.text(c,r,'%.3f'%x,ha='center',va='center',color='white' if x>.7 else '#153936',fontsize=10)
        p.set_xticks(range(7),['嵌入行','合并','权重','残差','Q','K','V'])
        p.xaxis.tick_top();p.set_yticks(range(10),roles if not i else ['']*10)
        p.tick_params(length=0,pad=8)
        p.axvline(2.5,c='white',lw=4)
        p.set_title(titles[i]+'    /    梯度余弦                        分路投影',loc='left',pad=12,fontsize=12)
    fig.subplots_adjust(left=.129,right=.985,top=.775,bottom=.13,wspace=.04)
    fig.text(.027,.933,'同一张词嵌入表，换一种问法会收到怎样的学习信号？',size=17,weight='bold')
    fig.text(.027,.056,'P4652    32 科、64 个教学方向均值。左三列相对于原问，右四列是各自总梯度上的有符号投影。异科行含回退样本，严格子集另列。',size=10)
    fig.savefig(B/'gradient.png');plt.close(fig)
def tables():
    out=['# P4652　逐条件复算','各模型独立计算。区间为按科等权重抽 5,000 次的 95% 百分位区间，未校正多重比较。n 依次为方向与科数，少于 12 科为描述。答题命中和翻转列为逐方向计数。保留原始 CSV 与完整分数。']
    for title,t in zip(titles,tags):
        g,k,m,j,c=[load(t,x)for x in ['grad','kernel','main','pair','checks']]
        out+=['## '+title,'### 梯度、归因与对照','|上下文|E 行余弦|去 ID 合并|W 全题|W 物名|','|---|---|---|---|---|']
        for r,label in enumerate(roles):
            out.append('|'+label+'|'+'|'.join(fmt(g[str(r)].get(n))for n in ['E','pooled','W','Wname'])+'|')
        for r in ['alias','tail','head']:
            out.append('|'+r+' n='+str(g[r]['directions'])+'|'+'|'.join(fmt(g[r].get(n))for n in ['E','pooled','W','Wname'])+'|')
        out+=['E 按输入表 ID 对齐，合并先对自身物名行求和。W 物名两边只计物名来源并独立归一化。alias 为真减错俗名，tail 为异科共用种加词词片减其同属零重叠对照，head 为异科共用属名词片减零重叠，head 的对照未配同属。四问有效维数 '+fmt(g['effective_dim4'])+'（上限 4）。教学题输入行梯度原生坐标 90% 能量需要 '+fmt(k['native_E']['n90'])+' 个，最大坐标占比 '+fmt(k['native_E']['top1'])+'。','|W 余弦分解|物名同 ID|物名异 ID|两端非名|名与非名交叉|总计|','|---|---|---|---|---|---|']
        for r in [0,2,4,5,6,7,8,9]:
            out.append('|'+roles[r]+'|'+'|'.join(fmt(k[str(r)][n])for n in ['id','different','frame','cross','total'])+'|')
        out+=['复用的 25 条部位事实按物体重抽，相对于原问依次为改写、调换语序、同物不同部位。','|条件|E|W|','|---|---|---|']
        for r in ['1','2','3']:out.append('|'+r+'|'+fmt(g['part'][r]['E'])+'|'+fmt(g['part'][r]['W'])+'|')
        out+=['### 来源更新与共同、差异方向','分母 64，原始花色学名答对 '+str(m['baseGold'][0])+'，原答已是新色 '+str(64-m['initial'][0])+'，双向原始资格 '+str(m['pairQual'][1])+' 对。G 属名，T 种加词，A 完整首步。E/W 后缀指只装输入表或投影更新。C/D 为两步共同或差异增强，f 后缀为同剂量。','|更新|原问命中|原非目标转胜|原正确转胜|改写命中|真俗名命中|另一株改答|叶改答|严格双向|真减错俗名|异科 tail|','|---|---|---|---|---|---|---|---|---|---|---|']
        for n,x in {**m['arms'],**j['arms']}.items():
            out.append('|'+'|'.join(map(str,[n,x['hit'][0],x['new'][0],x['fromGold'][0],x['hit'][1],x['hit'][2],x['flip'][4],x['flip'][3],x['strictBoth'],fmt(x['alias']),fmt(x['tail'])]))+'|')
        out+=['|异科 tail 子集|方向 / 科|T|只装 E|只装 W|','|---|---|---|---|---|']
        for h in ['tail','length','noMixed','correct','both','all']:
            x=c[h];out.append('|'+h+'|%d / %d|'%(x['n'],x['families'])+'|'.join(fmt(x[k])for k in ['T','TE','TW'])+'|')
        out+=['length 要求外部两名等长，noMixed 去除属名与种加词共享行的 5 科，correct 两道外部题原答均正确，both 等长且答对，all 同时去 5 科。两步联合更新归一化后的共同能量占比 E、W 分别为 '+'，'.join(map(fmt,j['sharedEnergy']))+'。']
        for db,comp in [(m,'G_T'),(j,'C_D'),(j,'Cf_Df')]:
            out+=['### '+comp+' 配对','共同胜出、领先配平、原答正确且领先配平、跨名资格且领先配平、同剂量且领先配平的方向与科数依次为 '+' / '.join(str(db['tests'][comp+'_'+h]['n'])for h in ['common','tight','fromGold','qualified','equal'])+'。']
            r=db['tests'][comp+'_tight']
            if not r['n'][0]:continue
            out+=['|指标|前者|后者|后减前|','|---|---|---|---|']
            for key in ['lead','norm','teach','rewrite','rewriteHit','leaf','other','otherAbs','flip','alias','aliasHit','wrongAlias','tail','head','r9','r9Abs','flip9']:
                out.append('|'+key+'|'+'|'.join(map(fmt,r[key]))+'|')
            out+=['lead 为对最强对手的领先，norm 为两块合并更新范数，other 为另一株原问分差增量，Abs 取绝对值，flip 为改答率。r9 在首步为换问尾，在两步为另一株改写。alias、tail、head 有效方向与科数分别为 '+'、'.join(str(r[h+'N'])for h in ['alias','tail','head'])+'。']
    (B/'tables.md').write_text('\n\n'.join(out).replace('|\n\n|','|\n|')+'\n','utf8')
if __name__=='__main__':
    check_write(B,20<<20)
    heat()
    if len(sys.argv)==1:tables()
