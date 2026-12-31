from p4802_plot import *

# Pairwise sign visualization. Same signed stimulus, distinct contexts.
fig,axes=plt.subplots(1,3,figsize=(15,6.9))
fig.subplots_adjust(left=.063,right=.97,wspace=.25,top=.73,bottom=.245)
fig.text(.045,.905,'B36   |   相同首词元，为什么消融方向会反转？',fontsize=21,weight='bold')
fig.text(.045,.823,'每条线是一对颜色与名称问答。同一单元左侧清零自然乘积，右侧比较固定正负增量。纵轴为两题的十一色响应余弦。',fontsize=12)
for panel,id in zip(axes,ids):
    sub=[r for r in get('signedPairs')if int(r['unit'])==id]
    panel.axhspan(-1,0,color='#f9eeeb');panel.axhline(0,color='#8b8585',lw=.9)
    for r in sub:
        val=[float(r[x])for x in ('naturalCos','fixedCos')]
        color='#bb5224' if r['flipZ']=='True' else '#067b82'
        panel.plot([0,1],val,color=color,alpha=.42,lw=1.3)
        panel.scatter([0,1],val,color=color,s=11,zorder=3)
    cnt=[sum(float(r[col])>0 for r in sub)for col in ('naturalCos','fixedCos')]
    panel.set_title(f'单元 {id}     同向 {cnt[0]} → {cnt[1]} 对',loc='left',pad=13)
    panel.set_xticks([0,1],['自然消融','固定增量']);panel.set_xlim(-.12,1.12);panel.set_ylim(-1.04,1.04)
    panel.set_yticks([-1,-.5,0,.5,1]);panel.tick_params(length=0,pad=7)
fig.text(.064,.122,'橙线   两题自然激活异号',color='#ae421f',weight='bold',fontsize=12)
fig.text(.33,.122,'青线   两题自然激活同号',color='#067b82',weight='bold',fontsize=12)
fig.text(.063,.055,'GLM-4-9B-Chat-HF     /     事后固定增量对照，31 对，不同单元共用这些题目。相对方向相近不代表作用幅度或最终答案相同。',fontsize=10)
fig.savefig(R/'direction.png',dpi=160)
