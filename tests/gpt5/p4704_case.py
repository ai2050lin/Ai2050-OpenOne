from p4704_charts import *
def plot():
    a=dict(np.load(R/'q/arms.npz'))
    i=367
    def gap(k):return float(a[k][i,8]-a[k][i,0])
    x=np.array([gap(k)for k in ['F000','X010','X001','X011']])
    y=np.array([gap(k)for k in ['F100','X110','X101','X111']])
    fig,(ax,by)=plt.subplots(1,2,figsize=(12.8,4),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(top=.74,bottom=.25,left=.11,right=.97,wspace=.33)
    fig.text(.03,.89,'铁勺在右，李子切片在左    /    改变六处查询对物名的打分',fontsize=15,weight='bold')
    for j,(u,v)in enumerate(zip(x,y)):
        col=green if v>u else rust
        ax.annotate('',(v,3-j),(u,3-j),arrowprops={'arrowstyle':'->','color':col,'lw':2.7})
        ax.scatter([u],[3-j],s=38,color=col)
        ax.text(5.9,3-j,f'{v-u:+.2f}',color=col,ha='right',va='center',weight='bold')
    ax.set_yticks(range(4),['同时交换','只交换 V','只交换 K','两者不动'])
    ax.axvline(0,color=gray,linewidth=.9);ax.set_xlim(-4,6.2);ax.set_ylim(-.55,3.55)
    ax.set_title('红分数 − 黑分数    /    圆点为原查询，箭头为改指')
    obs=np.load(R/'q/trace.npz')['obs']
    for j,col,text in [(i,blue,'指向铁勺'),(i^1,rust,'指向李子')]:
        by.plot(np.linalg.norm(obs[:,1024+j,:,0],axis=1),label=text,color=col,lw=1.9)
    by.set_title('同一个铁勺的写入强度    /    六处 O 分量范数')
    by.legend(frameon=False);by.grid(alpha=.16);by.set_xlabel('原生块编号')
    fig.text(.03,.045,'Qwen3-14B，第 367 行。左图只改名段打分，背景不动。右图为自然换问对照。颜色是模型在十一种候选中的偏好。',fontsize=10)
    fig.savefig(R/'case.png',dpi=160);plt.close(fig)
def offset():
    draw('offset','06   |   补充检验    /    先扣除模板共同项，hs[14] 还能减少多少预测误差？',
         '相对固定模板预测的误差改善（%）。需要同模板无标签输入批次。Qwen 为事后诊断，另两模型在读取结果前冻结补充方案。',
         ['物名写入','换向写入差','六处 V 差'],pct([[v[k]['h14']['R']for k in ['A','dA','dV']]for v in collection('offset')]),shades=[green,blue,purple])
if __name__=='__main__':
    plot()
    if (R/'llama_offset.json').exists():offset()
