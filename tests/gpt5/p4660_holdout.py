"""Display projection and actual held-out prediction separately."""
from p4660_plot import *
def plot():
    check_write(B,64<<20)
    data=[read(B/(tag+'_partial.json'))for tag in tags]
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    fig.subplots_adjust(left=.065,right=.975,bottom=.24,top=.72,wspace=.18)
    fig.text(.035,.893,'给出同一物体两次真实响应，能推算另外四次吗？',fontsize=17,weight='bold')
    fig.text(.035,.81,'六条探测方向任选两条，共 15 种分法。每次固定同一受体和异色参照。横线表示零变化基线。',fontsize=11)
    for i,label in enumerate(['Qwen3-14B','GLM-4-9B']):
        fig.text(.74+.13*i,.905,'● '+label,weight='bold',color=colors58[i],fontsize=11)
    for ax,keys,title,labels in zip(axes,[['wrong','shared','own'],['mean','flexible','fixed']],
            ['子空间可容纳的留出响应能量','实测响应预测的误差下降'],
            [['错物','训练共用','同物两条'],['旧均值','全矩阵回归','共享系数']]):
        y=[[model[j][k]for k in keys for j in [0,1]]for model in data]
        ax.axhline(0,color='#778899',lw=.9)
        ax.grid(axis='y',color='#e2e9ee')
        ax.tick_params(length=0,pad=5)
        ax.set_title(title,loc='left',fontsize=12,weight='bold')
        dots(ax,[k+' '+lang for k in labels for lang in ['英','中']],y)
    axes[0].set_ylim(-.02,.75)
    fig.text(.035,.054,'左图使用留出响应的真实投影系数。右图用旧对象学习系数，输入同一新对象两条实测响应。区间按类别重抽，属于追加探索。',fontsize=10)
    fig.savefig(B/'holdout.png',dpi=118)
    plt.close(fig)
if __name__=='__main__':plot()
