from p4657_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4657_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'text.color':'#19394c','xtick.color':'#395362','ytick.color':'#395362','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
inks=['#077e73','#7c53a3']
def load(name):return [read(B/(t+'_'+name+'.json'))for t in tags]
def canvas(title,note,headings):
    fig,axes=plt.subplots(2,2,figsize=(13.6,8.3))
    fig.subplots_adjust(left=.064,right=.979,top=.79,bottom=.108,wspace=.18,hspace=.49)
    fig.text(.036,.925,title,weight='bold',fontsize=20)
    fig.text(.037,.876,note,fontsize=11)
    for i,label in enumerate(['Qwen3-14B','GLM-4-9B']):
        fig.text(.731+.13*i,.939,'●  '+label,weight='bold',color=inks[i],fontsize=11)
    for ax,txt in zip(axes.flat,headings):
        ax.set_title(txt,weight='bold',loc='left',pad=10,fontsize=12)
        ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
        ax.grid(axis='y',color='#e3eaee')
    return fig,axes.flat
def bars(a,labels,values):
    X=np.arange(len(labels));a.axhline(0,color='#8698a2',lw=.8)
    for i,y in enumerate(values):
        bc=a.bar(X+(i-.5)*.39,y,.365,color=inks[i])
        a.bar_label(bc,labels=[format(v,'.2f')for v in y],color=inks[i],padding=2,fontsize=9)
    a.margins(y=.23,x=.03);a.set_xticks(X,labels)
def save(fig,file,note):
    fig.text(.037,.026,note,color='#486372',fontsize=10)
    fig.savefig(B/(file+'.png'),dpi=125);plt.close(fig)

def main():
    S=load('stats');T=load('dose');A=load('bridge')
    def h(i,j,k,p='daily'):return S[i][f'{p}_{j}_all']['metrics'][k][0]
    def comps(j,ks):return [[h(i,j,k)for k in ks.split()]for i in range(2)]
    def errplot(ax,series):
        for i in range(2):
            vals=np.array([S[i][f'{p}_{j}_all']['metrics'][k]for nm,p,j,k in series])
            ax.errorbar(np.arange(len(series))+(i-.5)*.20,vals[:,0],yerr=[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]],fmt='o',capsize=4,color=inks[i])
        ax.axhline(0,color='#698699',lw=1)
        ax.set_xticks(range(len(series)),[x[0]for x in series]);ax.margins(x=.10,y=.14)
    fig,(a,b,c,d)=canvas('同样答绿色，草坪和牧场的内部响应有何区别？',
        'A 只看 lawn。B–D 汇总新增日常物体 47 对，按 25 类等权。英、中均指英语问句中的物名。',
        ['A   保留配对平均值，擦掉 lawn 的差异后再救援','B   hs[8] 两处来源对 B13 残差的影响 · 英文名',
         'C   同样的交换，最终十一色响应更依赖物名 · 英文名','D   真名胜过错物，与恢复到原状是两项检验'])
    err=[]
    for tg in tags:
        r=next(x for x in csv.DictReader((B/(tg+'_items.csv')).open(encoding='utf-8-sig'))if x['index']=='48'and x['side']=='0')
        assert r['name']=='lawn' and r['both']=='1'
        err.append([1000*float(r[k]) for k in ('pairErase','pairAlias','pairWrong','own')])
    bars(a,['擦除','补「草坪」差异','补「牧场」差异','自身回放'],err);a.set_ylabel('分数均方误差 × 1000')
    for ax,m in [(b,'r'),(c,'y')]:
        bars(ax,['物名位置','提问位置','交互'],np.array(comps(0,f'{m}_name {m}_tail {m}_inter'))*100)
        ax.set_ylabel('四格效应平方份额（%）')
    errplot(d,[(nm+'·'+label,'daily',j,k)for k,label in [('vs_wrong','真减错'),('alias','真名 R')]for j,nm in enumerate(['英','中'])])
    save(fig,'results','A 误差越低越好。B、C 按 typical 换成 usual 的响应计算。D 为去公共方向后的整体残差，R = 0 表示与擦除相同，误差线为 95% 簇区间。')
    fig,(a,b,c,d)=canvas('同一差异换个名称，补回多少才合适？',
        'A、B 为日常组对内差异 D 的探索性剂量测试。实线连接实测点，空心圆为测量中间剂量前的预报。',
        ['A   英文名受体，中文名提供差异','B   中文名受体，英文名提供差异',
         'C   日常物体与植物的差异 · 四分之一剂量','D   从早层预报 B13 残差 · 日常英文名'])
    for j,ax in enumerate([a,b]):
        ax.axhline(0,color='#8da0a8',lw=.9)
        for i in range(2):
            m=T[i][f'daily_{j}_all']
            x=[-.5,-.25,.25,.5]
            ax.plot([-.5,-.25,0,.25,.5,1],[m['R-0.5'][0],m['R-0.25'][0],0,m['R0.25'][0],m['R0.5'][0],h(i,j,'pairAlias')],'.-',color=inks[i],lw=2)
            ax.scatter(x,[m['pred'+str(z)][0] for z in x],facecolors='none',edgecolors=inks[i],s=76)
        ax.set_xticks([-.5,-.25,0,.25,.5,1],['−½','−¼','擦除','¼','½','全量']);ax.set_ylabel('对内差恢复 R')
    for i in range(2):
        q=np.array([T[i][k+'_all']['R0.25']for k in ['daily_0','daily_1','plant_0','plant_1']])
        c.errorbar(np.arange(4)+(i-.5)*.20,q[:,0],yerr=[q[:,0]-q[:,1],q[:,2]-q[:,0]],fmt='o',capsize=4,color=inks[i])
    c.axhline(0,color='#8698a2');c.set_xticks(range(4),['日常·英','日常·中','植物·学名','植物·俗名']);c.margins(x=.11,y=.13)
    bars(d,['词形','嵌入','物名','问尾','联合'],comps(0,'fit_form fit_E fit_name fit_tail fit_joint'))
    save(fig,'checks','A–C 正剂量沿同物异名，负剂量沿配对错物。C 误差线为 95% 簇区间。D 为相对零预测的向量误差改善。各图均为全组，未筛掉模型答错题。')
if __name__=='__main__':main()
