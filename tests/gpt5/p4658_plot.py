from p4658_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4658_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
 'text.color':'#1c3548','axes.labelcolor':'#1c3548','xtick.color':'#395362','ytick.color':'#395362',
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
colors58=['#007d76','#7560b1']
def panel(title,note,labels):
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    fig.subplots_adjust(left=.067,right=.978,bottom=.11,top=.79,hspace=.55,wspace=.19)
    fig.text(.035,.923,title,weight='bold',fontsize=19)
    fig.text(.035,.875,note,fontsize=11)
    for i,label in enumerate(['Qwen3-14B','GLM-4-9B']):
        fig.text(.746+.128*i,.93,'● '+label,weight='bold',color=colors58[i],fontsize=11)
    for ax,txt in zip(axes.flat,labels):
        ax.set_title(txt,weight='bold',loc='left',pad=11,fontsize=12)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#e2e9ee')
        ax.axhline(0,color='#8fa4b3',lw=.8)
    return fig,axes.flat
def save(fig,name,note):
    fig.text(.035,.026,note,fontsize=10)
    fig.savefig(B/(name+'.png'),dpi=118)
    plt.close(fig)
def bars(ax,labels,ys):
    x=np.arange(len(labels))
    for j,vals in enumerate(ys):
        rect=ax.bar(x+(j-.5)*.395,vals,.37,color=colors58[j])
        labels58=[f'{y:.3f}' if abs(y)<.005 else f'{y:.2f}' for y in vals]
        ax.bar_label(rect,labels=labels58,color=colors58[j],padding=3,fontsize=9)
    ax.set_xticks(x,labels)
    ax.margins(y=.27,x=.04)
def dots(ax,labels,ys):
    for j,series in enumerate(ys):
        m,l,h=np.array(series).T
        ax.errorbar(np.arange(len(labels))+(j-.5)*.19,m,yerr=[m-l,h-m],color=colors58[j],capsize=4,fmt='o')
    ax.set_xticks(range(len(labels)),labels)
    ax.margins(y=.13,x=.10)
def main():
    rescue=[read(B/(tag+'_rescue.json'))for tag in tags]
    fig,(a,b,c,d)=panel('番茄酱和辣酱都答红，换个名称该补多少？',
        'A 用英文 ketchup 做受体，B–D 汇总两模型均答对的物体。英、中表示英文问句中使用的物名。',[
        'A   补回中文名提供的差异 · 番茄酱的实际恢复 R','B   四分之一剂量的跨名称恢复 R 与 95% 区间',
        'C   英文名受体 · 不同方案选定剂量后的实际 R','D   中文名受体 · 不同方案选定剂量后的实际 R'])
    values=[]
    for tag in tags:
        rows=list(csv.DictReader((B/(tag+'_rescue.csv')).open(encoding='utf-8-sig')))
        row=next(r for r in rows if r['name']=='ketchup')
        values.append([1-float(row['loss_'+k])/float(row['loss_erase'])for k in ['quarter','half','plus','h8']])
    bars(a,['¼','½','全量','hs[8] 选量'],values)
    dots(b,['共答·英','共答·中','新类·英','新类·中'],[[s[j][p]['R_quarter']for p in ['strict','new']for j in range(2)]for s in rescue])
    for j,ax in enumerate([c,d]):
        bars(ax,['固定 ¼','训练均值','加嵌入','加 hs[4]','加 hs[8]','直接回归'],[[s[j]['strict']['R_'+k][0]for k in ['quarter','mean','E','h4','h8','direct']]for s in rescue])
    save(fig,'dose','R = 1 表示完全恢复，0 表示与擦除相同。共答 37 对、20 类，其中新类 20 对、11 类。预测按词形、嵌入与早层依次增加特征。')
    paths=[read(B/(tag+'_paths.json'))for tag in tags]
    fig,(a,b,c,d)=panel('换掉物名后，哪些位置把变化传到输出？',
        '固定 hs[8] 的物名交换，再从 hs[14] 分别恢复末两词、其余提问位置和物名。图中均为共同答对的 37 对物体。',[
        'A   英文名 · 三路沿总变化的投影','B   中文名 · 三路沿总变化的投影',
        'C   只保留单路与三路相加的恢复 R · 英文名','D   钳回 B13 残差后，换词响应回到原生的比例'])
    for j,ax in enumerate([a,b]):
        bars(ax,['末两词继承','其余提问位置','后续物名重读'],[[x[j]['strict']['share_'+k][0]for k in ['end','other','read']]for x in paths])
    bars(c,['末两词','其余提问','物名重读','三路相加'],[[x[0]['strict'][k][0]for k in ['only_end','only_other','only_read','add']]for x in paths])
    dots(d,['残差·英','残差·中','随机·英','随机·中'],[[x[j]['strict']['reverse_'+k]for k in ['clamp','random']for j in [0,1]]for x in paths])
    save(fig,'paths','A、B 为 Shapley 有符号投影，总和为 1。C 的参照为完整交换。D 的参照为原生，误差线为按类别重采样的 95% 区间。')
if __name__=='__main__':main()
