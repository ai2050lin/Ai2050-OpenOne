"""Static scientific figure of the two prespecified comparisons."""
from p4780_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4780')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

def main():
    c=read(R/'conclusion.json')
    F=c['groups']['full']['both'];g=F['sources']
    styles={'full':'三处俱全','omit':'无末表','once':'仅题头＋示范答案','natural':'自然指令'}
    source={'H':'题头','D':'示范','F':'末表'}
    fig,(aa,bb)=plt.subplots(1,2,figsize=(11.3,4.8),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(left=.185,right=.94,top=.76,bottom=.21,wspace=.48)
    fig.text(.028,.91,'正确码从第一项移到第二项时，10857 的 Up 改变了多少？',fontsize=16,weight='bold')
    fig.text(.029,.835,'Llama-3.1-8B    /    B18 · 10857    /    64 对体育与天气引文    /    P4780',color='#576e82')
    c1,c2,c3='#146585','#ca6718','#828798'
    def err(ax,x,y,col,mark='o'):
        mid,lo,hi=x
        ax.plot([lo,hi],[y,y],color=col,lw=2)
        ax.scatter(mid,y,s=36,color=col,marker=mark,zorder=3)
    for ax in [aa,bb]:
        ax.grid(axis='x',alpha=.15);ax.axvline(0,lw=.8,color='#99aabd')
        ax.tick_params(length=0,pad=7)
    names=[];yy=[]
    for style,desc in styles.items():
        r=c['groups'][style]['both']
        for k,v in r['sources'].items():
            y=-len(names);yy.append(y)
            names.append(desc+' · '+source[k]+(' *'if not r['eligibility']else ''))
            err(aa,v['up']['clean'],y,c1 if r['eligibility']else c3)
            aa.text(1.01,y,'%+.3f'%v['up']['clean'][0],transform=aa.get_yaxis_transform(),ha='left',va='center',fontsize=9)
    aa.set_yticks(yy,names);aa.set_ylim(min(yy)-.65,.75);aa.set_title('单独改变一处排列',loc='left',pad=12)
    bb.set_title('三处俱全时，撤掉相应来源',loc='left',pad=12)
    for y,(k,v) in enumerate(g.items()):
        for a,dy,col,mark in [('clean',.21,c1,'o'),(k,0,c2,'s'),(k+'Equal',-.21,c3,'^')]:
            err(bb,v['up'][a],-y+dy,col,mark)
    bb.set_yticks([0,-1,-2],list(source.values()));bb.set_ylim(-2.47,.52)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],marker=m,color=t,lw=0,label=s)for t,m,s in [(c1,'o','原样'),(c2,'s','三头撤该表'),(c3,'^','等幅旋转对照')]],loc='center',bbox_to_anchor=(.778,.103),frameon=False,ncol=3,handletextpad=.3,columnspacing=.8,fontsize=9)
    fig.text(.03,.043,'横轴为 Up 均值差，线段为句对重采样区间（三处俱全 98.33%，其余 95%）。星号标出未过行为门的格式，仅供诊断。',fontsize=9,color='#576e82')
    fig.savefig(R/'sources.png',dpi=165)
if __name__=='__main__':main()
