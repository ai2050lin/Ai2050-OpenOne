"""Paired part accuracy and name form control."""
from p4673_plot import layout,bars,save,models,titles,B,read,np,ink
data=[read(B/(tag+"_order_results.json")) for tag in models]
fig,axes=layout("同一个物体，同时答对内外两色有多难？","左图分母是 39 个内外标注色不同的物体，各取中英两种名称。右图仅展示西瓜，格内顺序为外部、内部。")
keys=["orig","reverse","single","question","short"]
labels=["双指令","列表反序","单指令","直接问","短填空"]
bars(axes[0],labels,[[x[k]["both"]*100/78 for k in keys] for x in data],"内外两问同时答对的比例（%）")
ax=axes[1]
ax.set_xlim(-.5,3.5)
ax.set_ylim(5.55,-.5)
ax.set_title("西瓜  ·  对照标注为绿、红",loc="left",weight="bold")
ax.set_yticks(range(6),labels+["果皮和果肉"])
ax.set_xticks(range(4),["Qwen 英名","Qwen 中名","GLM 英名","GLM 中名"],fontsize=9)
zh=dict(zip("black blue brown gray green orange pink purple red white yellow".split(),"黑蓝棕灰绿橙粉紫红白黄"))
for x,d in enumerate(data):
    for y,k in enumerate(keys+["part"]):
        for j in range(2):
            a,b=d[k]["examples"][j]
            color="#007570" if (a,b)==("green","red") else "#b5491b"
            ax.text(2*x+j,y,zh[a]+"、"+zh[b],color=color,weight="bold",ha="center",va="center")
ax.axvline(1.5,color="#c1ccd7",lw=1)
save(fig,"order.png","双指令为基准问法，其他列为事后对照。全部使用英文指令。直接问和短填空同时改变词汇、长度和格式，不能单独归因于其中一项。")

