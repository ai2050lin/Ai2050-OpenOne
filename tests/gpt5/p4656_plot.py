from p4656_analysis import *
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4656_mpl')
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
    H=load('predictions');P0=load('probe');S=load('swap');R=load('rescue')
    fig,(a,b,c,d)=canvas('只把 typical 换成 usual，变化怎样传到后面？','A 从大米的一次换词开始。B–D 对 38 个物体分组统计，使用英文物名。探索性干预单列在第二张图。',[
       'A   rice 末词 is 的相对位移  /  位移长度除以状态平均长度','B   B13 末两词单换响应  /  分支预测恢复率',
       'C   扣除问法均值后  /  hs8 对各层联合写入的恢复率','D   局部雅可比  /  同问法换同色物的相似度优势'])
    for i,t in enumerate(tags):
        z=np.load(B/(t[0]+'2/movement.npz'))
        k=sorted(map(int,z.files))
        a.plot(k,[z[str(j)][110,2,3]for j in k],c=inks[i],marker='.',lw=2)
        v=H[i]
        c.plot(blocks[1:],[v['joint'+str(j)]['english']['ind_single']['hs8'][0]for j in blocks[1:]],color=inks[i],marker='o',lw=2)
        for name,style in [('actual','-'),('permuted','--')]:
            d.plot(blocks,[P0[i]['terminal'+str(j)]['sameTail'][name][0]for j in blocks],style,c=inks[i],lw=2,marker='o'if style=='-'else None)
    for ax in [c,d]:
        ax.set_xticks(blocks[1:]);ax.axhline(0,c='#8299a6',lw=.7)
    a.set_xticks([0,4,8,14,20,26,32,40]);a.set_ylim(bottom=0)
    bars(b,['Gate','Up','乘积','注意力','联合','联合均值'],[[v[k+'13']['english']['single']['hs8'][0]for k in branches]+[v['joint13']['english']['single']['mean'][0]]for v in H])
    save(fig,'results','B、C 汇总四条单换边。D 正值表示更像同问法，负值表示更像同物名。实线为真实反传方向，虚线为同一目标下物体错配。连线只引导阅读。')
    fig,(a,b,c,d)=canvas('从相似到调用，另一种名称能救回多少？','A 为仅换 typical / usual 的原模型干预。B–D 检查英文和中文物名，问句其余部分仍用英语。',[
       'A   只换末两词残差  /  英文物名，蓝色领先分恢复率','B   B13 跨名响应余弦  /  扣各自问法均值',
       'C   擦除 B13 换词增量后救援  /  英文物名，蓝色领先分','D   擦除 B13 换词增量后救援  /  中文物名，蓝色领先分'])
    bars(a,['B8','B14','B26'],[[v[f'margin_english_1_{j}']['R'][1][0]for j in [8,14,26]]for v in S])
    bars(b,['同物异名','同色错物','两者差值'],[[v['joint13']['align']['single'][k][0]for k in ['true','wrong','gain']]for v in H])
    for ax,lang in zip([c,d],languages):
        bars(ax,['同物异名','同色错物','等幅错物','训练均值','hs8 预报'],[[v['margin_'+lang]['R'][k][0]for k in ['alias','wrong','sameNorm','mean','hs8']]for v in R])
    save(fig,'checks','A 以换问法的自然变化为参照。C、D 是追加探索，以局部擦除造成的误差为参照，1 表示完全恢复，负值表示损伤加重。')
if __name__=='__main__':main()
