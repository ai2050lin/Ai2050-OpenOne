from p4655_score import *
import os
check_write(B,32<<20)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4655_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'text.color':'#19394c','xtick.color':'#395362','ytick.color':'#395362','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
inks=['#077e73','#7c53a3']
def load(name):return [read(B/(t+'_'+name+'.json'))for t in tags]
def canvas(title,note,headings):
    fig,axes=plt.subplots(2,2,figsize=(13.6,8.3))
    fig.subplots_adjust(left=.064,right=.979,top=.79,bottom=.108,wspace=.18,hspace=.49)
    fig.text(.036,.925,title,weight='bold',fontsize=21)
    fig.text(.037,.876,note,fontsize=11)
    for i,label in enumerate(['Qwen3-14B','GLM-4-9B']):
        fig.text(.731+.13*i,.939,'●  '+label,weight='bold',color=inks[i],fontsize=11)
    for ax,txt in zip(axes.flat,headings):
        ax.set_title(txt,weight='bold',loc='left',pad=10,fontsize=12)
        ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
        ax.grid(axis='y',color='#e3eaee')
    return fig,axes.flat
def bars(a,labels,values,fmt='.2f'):
    X=np.arange(len(labels))
    a.axhline(0,color='#8698a2',lw=.8)
    for i,y in enumerate(values):
        bc=a.bar(X+(i-.5)*.39,y,.365,color=inks[i])
        a.bar_label(bc,labels=[format(v,fmt)for v in y],color=inks[i],padding=2,fontsize=9)
    a.margins(y=.19,x=.03);a.set_xticks(X,labels)
def save(fig,file,note):
    fig.text(.037,.029,note,color='#486372',fontsize=10)
    fig.savefig(B/(file+'.png'),dpi=135);plt.close(fig)
def main():
    inp=load('analysis');J=[s['jac']for s in inp];H=[s['pred']for s in inp]
    F=load('factor');E=load('transfer')
    fig,(a,b,c,d)=canvas('同一个 rice，换问法时哪一层开始不同？','固定末位反传信号，扣除原样直通。比较“同问法换成鸡蛋”和“保留大米换问法”两种改动。',[
        'A   同问法换同色物的相似度优势  /  末位，38 个物名','B   末位梯度转向  /  从左至右由输出向输入累积',
        'C   B14–25 换问尾的教学增益恢复率  /  越接近 1 越好','D   从输入预报首层物名梯度  /  方向余弦'])
    for i,j in enumerate(J):
        pts=np.array([j[f'{k}-{k}']['end']['sameMinusTail']for k in range(40)])
        a.plot(range(40),pts[:,0],c=inks[i],lw=2)
        a.fill_between(range(40),pts[:,1],pts[:,2],color=inks[i],alpha=.13)
        b.plot(range(41),[j[f'{k}-{k}']['outgoing'][0]for k in range(40)]+[j['0-39']['incoming'][0]],c=inks[i],lw=2.2)
    a.axhline(0,color='#819099',lw=.9)
    a.set_xticks([0,8,14,20,26,32,39],['B0','8','14','20','26','32','39'])
    b.set_xticks([40,32,26,20,14,8,0],['hs40','32','26','20','14','8','hs0']);b.invert_xaxis()
    for ax in [a,b]:
        for lo,hi in [(8,14),(26,32)]:ax.axvspan(lo,hi,alpha=.05,color='#396580')
    bars(c,['问尾 K/V','残差','MLP','单项相加','联合替换'],[[t['gain']['14']['R'][v][0]for v in ['1','2','4','sum','7']] for t in F],'.3f')
    bars(d,['只看问法','词形','嵌入加法','嵌入交互','交互去均值'],[[t[k]['D'][0]for k in methods[1:]]+[t['product']['centerD'][0]]for t in H],'.3f')
    save(fig,'results','A 正值表示同问法更相似，负值表示同物名更相似。阴影为逐层区间。B 用 1 − 余弦。C 负值表示比预报零变化更差。D 最后一组为去除各问法平均后的诊断。')
    R=load('reverse');S=load('positions')
    fig,(a,b,c,d)=canvas('改变的是两个词，沿途留下了什么？','A 用大米的实测值。B–D 以 13 个物体组等权统计。两种问法沿用同一份教学增量。',[
       'A   大米的蓝色领先分  /  负值表示仍未胜出','B   相似度优势  /  再换一次来向和随机来向',
       'C   单换两处残差的增益恢复率  /  每组两个词','D   预计蓝色胜出所需分差  /  平均绝对误差'])
    bars(a,['问法一原始','问法二原始','问法一更新后','问法二更新后'],[np.array(t['rice']).ravel()for t in F])
    bars(b,['8–13 反向','8–13 随机','26–31 反向','26–31 随机'],[[t[k][v][0]for k in ['8','26']for v in ['reverse','random']]for t in R])
    bars(c,['8 改词','8 末两词','14 改词','14 末两词','26 改词','26 末两词'],[[t['gain'][k][v][0]for k in ['8','14','26']for v in ['words','colorIs']]for t in S])
    bars(d,['只看问法','词形','嵌入加法','嵌入交互'],[[t[k]['MAE'][0]for k in methods[1:]]for t in H])
    save(fig,'checks','问法一、二分别以 The usual、Its typical 开头，末两词均为 color is。B、C 为开封后追加对照。C 的数字为段首块号。D 误差越小越好。')
if __name__=='__main__':main()
