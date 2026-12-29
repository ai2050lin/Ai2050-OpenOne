"""Offline, publication-style interval plots. No client code."""
from p4720_pairs import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4720_fonts'
check_write(fontdir,4<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#b4c2cb','xtick.color':'#435d72',
    'ytick.color':'#1c3852','text.color':'#173148','axes.titleweight':'bold','axes.unicode_minus':False})
teal,blue,rust,muted,violet='#00766b','#306b9f','#ad431f','#6a8191','#7147a3'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def figure(stem,title,note,cats,labels,values,foot,series,unit=100,cols=None):
    n=len(labels);height=2.03+n*.73
    fig,axes=plt.subplots(1,3,figsize=(13.0,height),sharey=True)
    fig.subplots_adjust(left=.136,right=.96,top=1-1.50/height,bottom=.60/height,wspace=.17)
    fig.text(.022,1-.31/height,title,weight='bold',fontsize=15)
    fig.text(.022,1-.63/height,note,color='#425e73',fontsize=10)
    fig.text(.022,.18/height,foot,color='#425e73',fontsize=9.5)
    colors0=cols or [teal,blue,rust]
    for j,k in enumerate(cats):
        fig.text(.022+.216*j,1-.94/height,'●  '+k,color=colors0[j],fontsize=10,weight='bold')
    data=unit*np.array(values)
    a=min(0,data.min());b=max(0,data.max());width=b-a
    for i,ax in enumerate(axes):
        ax.set_title(names[i],fontsize=11,pad=7)
        ax.set_yticks(np.arange(n),labels);ax.tick_params(axis='y',length=0,pad=7)
        ax.set_ylim(n-.5,-.5);ax.axvline(0,lw=.9,color='#8ba2b2')
        ax.set_xlim(a-.05*width,b+.34*width)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',alpha=.15);ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
        for h in range(n):
            if h%2==0:ax.axhspan(h-.48,h+.48,color='#f3f7f9',zorder=-1)
            for j,(avg,lo,hi) in enumerate(data[i,h]):
                y=h+(j-(len(cats)-1)*.5)*(.32 if len(cats)<3 else .265)
                color=colors0[j];ax.plot([lo,hi],[y,y],color=color,lw=1.9)
                ax.scatter([avg],[y],s=26,color=color,zorder=4)
                digits=2 if stem=="forecast" or unit!=100 else 1
                ax.text(hi+.04*width,y,f'{avg:.{digits}f}'+series,fontsize=9,va='center',color=color)
    fig.savefig(R/(stem+'.png'),dpi=148);plt.close(fig)



def sensitivity(stats):
    fig,axes=plt.subplots(2,3,figsize=(13.3,6.9),gridspec_kw={'height_ratios':[1.15,1]})
    fig.subplots_adjust(left=.063,right=.979,top=.80,bottom=.115,hspace=.55,wspace=.23)
    fig.text(.02,.935,'哪一层改变最终响应，哪一层抵消其他层？',fontsize=16,weight='bold')
    fig.text(.02,.875,'B14–25 逐层单独加同样长度的 V 余项。上排看十一色响应强度，下排看沿所有层合成方向的贡献。',fontsize=10)
    for j,a in enumerate(stats):
        layer=a['stages']['layer']
        xx=np.arange(14,26)
        top,bot=axes[:,j]
        top.set_title(names[j],pad=11)
        top.plot(xx,layer['rms'],color=blue,marker='o',markersize=4)
        hi=np.argmax(layer['rms']);top.set_ylim(0,max(layer['rms'])*1.34)
        top.annotate('B'+str(hi+14)+'   %.3f'%layer['rms'][hi],(xx[hi],layer['rms'][hi]),textcoords='offset points',xytext=(-3 if hi>8 else 0,10),ha='right' if hi>8 else 'center',weight='bold',color=blue)
        y,l,h=np.array(layer['fraction']).T*100
        bot.bar(xx,y,width=.66,color=np.where(y>=0,teal,rust))
        bot.errorbar(xx,y,[y-l,h-y],fmt='none',ecolor='#354857',capsize=2,lw=.8)
        bot.axhline(0,color=muted,lw=.7)
        for ax in [top,bot]:
            ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.set_xticks(xx);ax.tick_params(labelsize=8)
            ax.set_xlim(13.35,25.65)
        if not j:
            top.set_ylabel('均方根响应');bot.set_ylabel('有符号贡献（%）')
    fig.text(.021,.035,'第二组 80 个接收对，4 个固定供体。每模型下排贡献合计 100%。负值表示局部抵消。区间按接收对重抽，纵轴各自定标。',fontsize=9)
    fig.savefig(R/'sensitivity.png',dpi=154);plt.close(fig)
def heat():
    fig,axes=plt.subplots(1,3,figsize=(13.2,5.85))
    fig.subplots_adjust(left=.064,right=.93,top=.78,bottom=.16,wspace=.26)
    fig.text(.02,.925,'单层 V 干预如何传播到后续层',weight='bold',fontsize=16)
    fig.text(.02,.858,'横轴为干预层，纵轴为后续读出层。每列按该次写入后首个末位响应归一化，白色区域表示尚未干预。',fontsize=10)
    ratio=[]
    for tag in MODELS:
        a=np.load(R/'basis'/tag[0]/'test.npz')['trace'].mean((2,3))
        t=a/a.diagonal()
        t[np.arange(len(t))[:,None]<np.arange(12)]=np.nan
        ratio.append(t)
    vmax=max(np.nanmax(a)for a in ratio)
    for i,(ax,h) in enumerate(zip(axes,ratio)):
        im=ax.imshow(h,cmap='viridis',aspect='auto',vmin=0,vmax=vmax,interpolation='nearest')
        ax.set_title(names[i],pad=8)
        ax.set_xticks(range(12),np.arange(14,26));ax.tick_params(labelsize=8)
        rows=np.unique(np.r_[np.arange(0,len(h)-1,3),len(h)-1])
        ax.set_yticks(rows,['B'+str(14+j) for j in rows])
    fig.colorbar(im,cax=fig.add_axes([.945,.16,.009,.62]))
    fig.text(.02,.047,'每格为末位隐藏状态差分长度的平均值相对起点的倍数，合并 160 对、两种物序、四个供体。长度增长不能直接推断颜色读出增大。',fontsize=9)
    fig.savefig(R/'propagation.png',dpi=154);plt.close(fig)
def charts():
    stats=[read(R/(k+'_score.json'))for k in MODELS]
    sensitivity(stats);heat()
    figure('mix','提前预测四种未测幅度分配','从同一接收者的 12 次单层测量合成。比较保留分层差异、抹平差异和反转分配。横轴为十一色相对误差，越小越好。',
        ['分层合成','各层视为相同','幅度顺序反转'],['前六层更重','后六层更重','隔层增强','正弦变化'],
        [[[s['stages'][str(j)][k]for k in ('local','flat','back')]for j in range(4)]for s in stats],
        '误差为预测与实测之差的范数除以实测范数。第二组 80 对，98.33% 区间。此图允许使用各接收者单层干预，不代表仅由词嵌入预测。','%')
    figure('early','换一批接收者后，能否预报具体差异？','前 80 对拟合，后 80 对验证。左侧负值表示误差比基线大。最后两行额外留出植物属。',
        ['词嵌入','hs[8]','hs[14]'],['整体响应','四供体交互','跨属个体交互','同属个体之差'],
        [[[s['stages']['all']['early'+k+h]for k in ('0','8','14')]for h in ('','Int')]+[[s['forecast']['plant'+k+h]for k in ('0','8','14')]for h in ('','Gap')]for s in stats],
        '整体响应以训练接收者均值为基线，其余以扣除两端主效应后的零交互为基线。四供体为固定方向，植物为独立预测任务。','%')
    if (R/'transfer/result.json').exists():
        hold=read(R/'transfer/result.json')['scores'];main=stats[2]['forecast']
        fig,ax=plt.subplots(figsize=(10.5,4.6))
        fig.subplots_adjust(left=.19,right=.914,bottom=.22,top=.75)
        fig.text(.02,.92,'Llama 的早期预测能否迁移到新属和新接收者？',fontsize=15,weight='bold')
        fig.text(.02,.837,'平方误差相对零交互的减误率，越高越好。负值表示增加误差。横线为 98.33% 区间。',fontsize=10)
        ax.axvline(0,color=muted,lw=1)
        for j,(vals,prefix,col) in enumerate([(main,'plant',blue),(hold,'pred',teal)]):
            for i,k in enumerate(['0','8','14','14Gap']):
                m,l,h=100*np.array(vals[prefix+k])
                pos=i+(j-.5)*.32
                ax.hlines(pos,l,h,color=col,lw=2)
                ax.scatter(m,pos,color=col,s=28,marker='so'[j])
                ax.text(h+.35,pos,f'{m:+.2f}%',color=col,va='center',fontsize=9)
        ax.set_yticks(range(4),['词嵌入','hs[8]','hs[14]','hs[14] 同属差'])
        ax.set_ylim(3.5,-.5);ax.set_xlim(right=ax.get_xlim()[1]+2.3);ax.grid(axis='x',alpha=.15)
        fig.text(.04,.044,'■ 主组按属五折留出',color=blue,weight='bold')
        fig.text(.34,.044,'● 追加验证，396 种、94 个新属、12 对新接收者',color=teal,weight='bold')
        fig.savefig(R/'replicate.png',dpi=152);plt.close(fig)
    if (R/'extension/summary.json').exists():
        e=read(R/'extension/summary.json')['model']
        figure('identity','同属同色条件下，真别名是否优于错物？','学名与别名 V 在相同接收者引出的响应余弦差。横线为 98.33% 区间，正值有利于真别名。',
            ['主组 700 条配对','扩样 767 条配对'],['全部','无三字符重叠','两别名等长','两物双名答对'],
            [[[s['alignment'][k]['adv'],e[tag][k2]['adv']]for k,k2 in [('all','extra'),('clean','extraClean'),('equal','extraEqual'),('strict','extraStrict')]]for tag,s in zip(MODELS,stats)],
            '同属配对按属等权，接收对与属双重重抽。扩样单独计算。行为合格子集仍受类别偏好和属数限制。','',1)
if __name__=='__main__':charts()
