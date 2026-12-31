"""Static scientific figure of the two prespecified comparisons."""
from p4781_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4781')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

def main():
    c=read(R/'conclusion.json')['groups']
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6))
    fig.subplots_adjust(left=.15,right=.91,top=.73,bottom=.23,wspace=.65)
    fig.text(.04,.895,'题头换序如何影响 10857，双头重新计算能否改善答案？',weight='bold',fontsize=16)
    fig.text(.04,.815,'P4781    /    Llama-3.1-8B    /    64 对新引文    /    末位冒号，首步输出',color='#536b80')
    for ax in (a,b):
        ax.grid(axis='x',alpha=.2);ax.axvline(0,color='#9aafbd',lw=1)
        ax.tick_params(length=0,pad=6);ax.set_ylim(-3.55,.55)
    for k,st in enumerate(['full','guided']):
        r=c[st]['all'];co=['#116789','#bd5721'][k]
        def point(ax,i,data):
            v,lo,hi=data;y=-i+.14-.28*k
            ax.plot([lo,hi],[y,y],color=co,lw=2)
            ax.scatter(v,y,color=co,marker=['o','s'][k],s=25,zorder=3)
            ax.text(1.02,y,f'{v:+.4f}',va='center',fontsize=9,color=co,transform=ax.get_yaxis_transform())
        for z,k0 in enumerate('QKVC'):point(a,z,r['shap']['up'][k0]['amount'])
        for z,k0 in enumerate(['intact','benefit','interaction','adaptive']):point(b,z,r['joint']['both'][k0])
        fig.text(.24+k*.29,.114,('●  完整码表'if not k else '■  单次码表＋自然问句')+(''if r['eligible']else'（未过行为门）'),color=co,weight='bold')
    a.set_title('H8 指向写入对 Up 排列差的贡献',loc='left',pad=13)
    b.set_title('保留 H24、H27 的示范答案写入',loc='left',pad=13)
    a.set_yticks([0,-1,-2,-3],['末位 Q','指向 K','指向 V','其他位置 K'])
    b.set_yticks([0,-1,-2,-3],['H8 完好时收益','H8 受损时收益','两者之差','重算减钳回'])
    fig.text(.04,.046,'左图按 24 种替换顺序平均，线段为 98.75% 区间。右图为正确码相对另一码的分差变化及 95% 区间。两图均按引文对重采样。',fontsize=9,color='#536b80')
    fig.savefig(R/'paths.png',dpi=165)
if __name__=='__main__':main()
