from p4669_plot import *
def compare():
    fig,axes=setup('抹去末位的焦点差，后面还能读回来多少？',
        '98 株，分别问花色与叶色。各层将两问末位状态都换成两者的平均值，保留各自完整前缀。')
    for i,ax in enumerate(axes[0]):
        tail=read(B/(tags[i]+'_transfer.json'))
        original=[data[i]['at'][str(k)]['rescue']['plant2'] for k in layers]
        for vals,text,col,style in [
            ([d['mid']for d in original],'保留的花叶差 · 主模板',teal,'o-'),
            ([tail[str(k)]['mid']for k in layers],'保留的花叶差 · 句尾选择',violet,'s--'),
            ([d['recover']['joint'][0]for d in original],'五群救援 · 主模板',brown,'^-')]:
            ax.plot(range(3),np.array(vals)*100,style,color=col,lw=2,label=text)
        ax.set_xticks(range(3),['B20','B28','B34'])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis='y',alpha=.2)
        ax.axhline(0,color=ink,alpha=.35)
    limits=[ax.get_ylim()for ax in axes[0]]
    for ax in axes[0]:
        ax.set_ylim(min(a for a,b in limits),max(103,max(b for a,b in limits)))
    save(fig,'compare','前两线以原始两问的十一色分差为分母，救援线以各题受损向量为分母，三条线各自计算投影。',axes[0,0])
if __name__=='__main__':
    check_write(B,1<<26)
    compare()
