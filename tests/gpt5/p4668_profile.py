from p4668_plot import setup,save,teal,purple,gold,names,ink
from p4668_eval import *
def signature_figure():
    fig,axes=setup('从七组干预响应能否识别当前问题？','用原 98 株植物拟合四类均值，迁移到其他植物。每题在花色、叶色、叶序、花季中四选一。')
    for i,tag in enumerate(['qwen','glm']):
        stats=read(B/(tag+'_signature.json'))
        ax=axes[0,i]
        ax.set_title(names[i],loc='left',weight='bold',fontsize=12)
        for kind,label,col in [('latin','80 株学名',teal),('common','同株俗名',purple),('season','118 株花季组',gold)]:
            scores=[stats[key][kind]for key in ['b20d5','b28d5','b34d5']]
            ax.plot(range(3),[100*v['rate'] for v in scores],'-o',c=col,label=label)
            ax.plot(range(3),[100*v['magnitude'] for v in scores],'--',alpha=.65,c=col)
        ax.axhline(25,c=ink,alpha=.6,ls=':')
        ax.set_xticks(range(3),['B20','B28','B34'])
        ax.set_yticks(np.arange(0,101,25),[str(j)+'%'for j in range(0,101,25)])
        ax.set_ylim(0,100)
        ax.grid(axis='y',alpha=.17)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.08),ncol=3,frameon=False)
    save(fig,'reuse','实线为七个群的相对作用，虚线为总幅度，点线为均衡猜测。均传播五层。这是问法识别率，四类属性答案另行评分。')
if __name__=='__main__':
    check_write(B,1<<26)
    signature_figure()
