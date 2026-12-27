"""A paired red versus green example conditional on the name form."""
from p4673_plot import layout,save,axes,titles,palette,models,B,np,csv,ink

fig,axes=layout("同一个西瓜，换成中文物名后，红绿竞争怎样改变？","纵轴为红色分数减绿色分数。正值偏红，负值偏绿。两种名称均使用相同英文指令，其他九色也可能胜出。")
for ax,tag,title in zip(axes,models,titles):
    records=list(csv.DictReader((B/(tag+"_focus.csv")).open(encoding="utf-8-sig")))
    for i,noun in enumerate(["watermelon","西瓜"]):
        row,=[r for r in records if r["name"]==noun]
        data=[float(row[k]) for k in ["m0","c1Margin","c4Margin","c2Margin","f2Margin","m1"]]
        xs=np.arange(len(data))+(i-.5)*.37
        ax.bar(xs,data,width=.35,color=palette[i],label=noun)
    ax.axhline(0,color=ink,lw=.9)
    ax.set_xticks(range(6),["外部原问","仅 H","仅 Q","仅 S","S＋自由 Q","内部原问"],fontsize=8)
    ax.set_title(title,loc="left",weight="bold")
    ymin,ymax=ax.get_ylim()
    ax.set_ylim(ymin,ymax+.24*(ymax-ymin))
    ax.grid(axis="y",color="#e1e9ed",lw=.7)
    ax.legend(frameon=False,ncol=2,loc="upper center",fontsize=9)
save(fig,"example.png","将外部问法的指定计算换为内部问法。H 为末位初态，Q 为各层查询，S 为末位前 14 个问尾位置的 K/V。仅 S 时 Q 固定为原问。")

