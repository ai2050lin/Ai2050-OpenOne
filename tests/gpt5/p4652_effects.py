from p4652_report import *
def effects():
    check_write(B,8<<20)
    fig,ax=plt.subplots(2,2,figsize=(11,5.65),dpi=130)
    for i,t in enumerate(tags):
        a=load(t,'main');b=load(t,'pair')
        for j,p in enumerate(ax[i]):
            if j==0:
                xs=[a['arms']['T'][k]for k in ['tail','alias']]
                ys=['异科共词片 − 不共用','真俗名 − 错物俗名'];plot=[x[0]for x in xs]
                p.set_xlim(-.08,.38)
                p.axvline(0,color='#99adaa',lw=.9)
                for r,(x,l,u) in enumerate(xs):
                    p.errorbar(x,1-r,xerr=[[x-l],[u-x]],color=col[r],fmt='o',capsize=4,lw=2)
                    p.text(u+.012,1-r,'%.3f'%x,va='center',fontsize=10)
                p.set_title(titles[i]+'     |     种加词更新后的额外偏移',loc='left',fontsize=11)
            else:
                v=b['tests']['Cf_Df_tight']
                n=v['n'][0];ys=['增强共同方向','增强差异方向']
                for r in range(2):
                    x=v['otherAbs'][r][0];p.barh(1-r,x,height=.46,color=col[r])
                    p.text(x+.03,1-r,'%.3f'%x,va='center')
                    p.text(.97,1-r,'改答 %d / %d'%(v['rawFlips'][r][4],n),ha='right',va='center',transform=p.get_yaxis_transform())
                p.set_xlim(0,max(x[0]for x in v['otherAbs'][:2])*1.75)
                p.set_title('同剂量且都教成功     |     另一株原问的绝对偏移',loc='left',fontsize=11)
            p.tick_params(length=0);p.set_yticks([1,0],ys);p.set_ylim(-.5,1.5)
            p.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
            p.tick_params(axis='x',labelsize=9)
    fig.subplots_adjust(left=.177,right=.98,top=.784,bottom=.155,wspace=.5,hspace=.72)
    fig.text(.023,.92,'P4652    /    词形干扰与同色保护分开检验',weight='bold',size=16)
    fig.text(.024,.048,'左侧为按科重抽的 95% 区间。右侧按科平均偏移，改答按方向计数。两模型各自选剂量，GLM 原始双向合格仅一对。',size=9.7)
    fig.savefig(B/'effects.png');plt.close(fig)
if __name__=='__main__':effects()
