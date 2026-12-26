from p4660_tables import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4660_mpl')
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
        labels58=[f'{y:.3f}' if abs(y)<.1 else f'{y:.2f}' for y in vals]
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
    check_write(B,128<<20)
    series=load_columns('main')
    def values(keys,point=False,average=False):
        y=np.array([[series[2*i+j][k]for k in keys for j in [0,1]]for i in range(2)])
        if point:y=y[...,0]
        if average:y=y.reshape(2,len(keys),2).mean(2)
        return y
    labels=['原配对','另一同色','异色']
    fig,(a,b,c,d)=panel('把米饭的读取对象换掉，哪些颜色的竞争关系会改变？',
         '上排固定英文 steamed rice 及问尾探测方向。每格为相对原读取的“白色减竞争色”响应变化。下排汇总 30 类受体。',
         ['Qwen3-14B  ·  蓝色增强白色优势，红色削弱','GLM-4-9B  ·  两图各自按最大绝对值定标',
          '物名 K 和 V 在联合变化上的投影份额','单换 K 和单换 V 相加后，剩余误差能量占比'])
    for ax,tag in zip([a,b],tags):
        with (B/(tag+'_margins.csv')).open(encoding='utf-8-sig')as stream:
            records=[r for r in csv.DictReader(stream)if r['index']=='0'and r['side']=='English']
        assert all(r['first']=='white' for r in records)
        assert [records[i]['donor']for i in (0,10,20)]==['steamed bun','porcelain plate','tomato juice']
        arr=np.array([[float(r[k])for r in records]for k in ['change_K','change_V','interaction','change_joint']]).reshape(4,3,10).transpose(1,0,2).reshape(12,10)
        ax.clear()
        vmax=abs(arr).max()
        ax.imshow(arr,aspect='auto',cmap='RdBu',vmin=-vmax,vmax=vmax)
        ax.set_xticks(range(10),list('黑蓝褐灰绿橙粉紫红黄'))
        ax.set_yticks([1.5,5.5,9.5],['馒头','瓷盘','番茄汁'])
        ax.tick_params(length=0,labelsize=9)
        for i in [3.5,7.5]:ax.axhline(i,color='white',lw=2.0)
        for i in range(12):
            ax.text(9.65,i,['K','V','交互','联合'][i%4],va='center',fontsize=8)
        ax.set_title(('Qwen3-14B' if tag=='qwen' else 'GLM-4-9B')+f'    色阶 ±{vmax:.3f}',loc='left',weight='bold',fontsize=12)
    keys=[name+'_j_'+key+'share'for name in roles for key in ['K','V']]
    bars(c,['原配 K','原配 V','同色 K','同色 V','异色 K','异色 V'],values(keys,True,True))
    dots(d,['配英','配中','同英','同中','异英','异中'],values([r+'_j_int'for r in roles]))
    save(fig,'competition','上排各自定标，蓝色表示白色相对响应增加，红色表示减少。左下把交互平分给 K 和 V 后做投影，再取两语言平均。右下为逐项 95% 区间。')
    fig,(a,b,c,d)=panel('六条相同的探测方向，能否用同一组低秩结构解释？',
         '异色重读前后的导数差。上排检验压缩，下排检验新问法下提前预报的准确性。英、中均指物名。',
         ['① 两个方向保留的变化能量','② 用旧物体确定输出方向，比较不同秩',
          '③ 预测三次联合重读的有符号响应变化','④ 仅看同一受体三个参照之间的变化'])
    bars(a,['逐例事后','共同输出','共同输入','随机输出'],values(['shift_oracle2','shift_shared2','shift_input2','shift_random2'],True,True))
    dots(b,['秩1 英','秩1 中','秩2 英','秩2 中','秩4 英','秩4 中'],values(['shift_shared1','shift_shared2','shift_shared4']))
    keys=['mean','scalar','form','E','h4','rank2','h8']
    labels=['均值','标量','词形','嵌入','hs4','hs8 秩2','hs8 全']
    for ax,prefix in [(c,'KV_j_R_'),(d,'within_')]:
        bars(ax,labels,values([prefix+k for k in keys],True,True))
        ax.tick_params(axis='x',labelsize=9)
    save(fig,'rank','柱形为两语言平均，点线为类别重抽逐项 95% 区间。下排为相对零变化的误差下降，负值表示误差增大。逐例事后值需已知该对象全部响应。')
if __name__=='__main__':main()
