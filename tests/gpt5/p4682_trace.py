"""Read-only table and diagram of the opened-row check."""
from p4682_plot import *
data=[read(B/f'{tag}_input.json') for tag in models]
f,axs=figpair('前八层改变了什么？','固定提问段，在 hs[8] 的材料记录段分别交换词嵌入直通差 E、前八层新增差 N，随后重算两段读取。')
for ax,r in zip(axs,data):
    bar(ax,[r['all']['lead'][k] for k in ['base','E','N','both','cut','ctrl','keep','ctrlkeep']],
        ['原问','只换 E','只换 N','都换','切断\n候选','切断\n对照','仅留\n候选','仅留\n对照'],[gray,blue,purple,green,red,gray,green,gray])
    ax.set_ylabel('目标色领先量（logit）')
save(f,'entry','已开封样本的探索性复核。后四项只比较活跃度相差不超过 5% 的配对。单换可能产生不自然的中间状态。')
f,axs=figpair('为什么末位几乎重建，答案仍然会变？','用自然换料的末位差为参照。B8–27 让提问段读取互换后的材料，B28 起禁止重读这些新材料。')
for ax,r in zip(axs,atlas):
    x=np.arange(9,41)
    v=np.array([r['bridge'][str(k)]['reconstruction'] for k in x])
    ax.fill_between(x,v[:,1],v[:,2],color=blue,alpha=.16)
    ax.plot(x,v[:,0],lw=2,color=blue)
    ax.axvline(28,c=red,ls='--')
    ax.set(xlim=(9,40),ylim=(0,1.1),xticks=[9,14,20,24,28,36,40],xlabel='已执行的层数')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    ax.set_ylabel('相对零差异的平方误差降低率')
    for k in [28,40]:
        ax.annotate('%.2f%%'%(100*v[k-9,0]),(k,v[k-9,0]),xytext=(-2,3 if k==28 else 10),textcoords='offset points',va='bottom',ha='right',color=green)
save(f,'gap','阴影为 32 对材料重抽的逐项 95% 区间。红线之后两条路径的前文缓存不同，末位差可能重新扩大。')
lines=['# hs[8] 已开封材料复核','', '正值表示目标色胜出。区间为按材料对重抽的探索性 95% 区间。']
for tag,r in zip(models,data):
    lines+=['','### '+tag,'','B28–35 的活跃度配平数为 '+str(r['nMatch']),'']
    with (B/f'{tag}_cases.csv').open(encoding='utf-8-sig') as file:rows=list(csv.DictReader(file))[:512]
    x=np.sign([float(i['bridge'])-float(i['cut'])for i in rows])
    y=np.sign([float(i['predLoss'])for i in rows])
    lines+=[f"主试损伤符号预报对 {(x==y).sum()}/512，恒猜损伤对 {(x>0).sum()}/512。改善召回 {((x<0)&(y<0)).sum()}/{(x<0).sum()}。",'']
    for k in ['all','equal','unequal']:
        if k not in r:continue
        v=r[k]
        lines+=[f"{k} · {v['families']} 对，{v['rows']} 行",'','|条件或差值|均值|区间|目标胜出|','|---|---:|---|---:|']
        for a,values in {**v['lead'],**v['effects']}.items():
            lines.append(('|%s|%.3f|[%.3f, %.3f]|%s|'%(a,*values,v['wins'].get(a,'—'))))
        lines.append('')
(B/'entry.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
