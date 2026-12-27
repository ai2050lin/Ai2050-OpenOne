"""Figures for the paired transfer study."""
from p4673_metrics import *
import os
os.environ["MPLCONFIGDIR"]=str(ROOT/"tests/gpt5_temp/p4673_mpl")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ink="#17364b"
palette=["#007570","#b74c19"]
titles=["Qwen3-14B","GLM-4-9B"]
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
    "text.color":ink,"axes.titlecolor":ink,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#c1ccd7","xtick.color":ink,"ytick.color":ink,"axes.unicode_minus":False})
res=[read(B/(tag+"_results.json")) for tag in models]
names=["内外焦点","动词改写","分隔格式","日光条件","位置距离"]

def layout(title,sub):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.093,right=.965,bottom=.21,top=.72,wspace=.29)
    fig.text(.035,.9,title,fontsize=17,weight="bold")
    fig.text(.035,.81,sub)
    for ax in axes:
        ax.set_axisbelow(True)
    return fig,axes


def save(fig,file,note):
    fig.text(.035,.04,note,fontsize=9)
    fig.savefig(B/file,dpi=130)
    plt.close(fig)


def bars(ax,items,values,title):
    lo=min(np.min(values),0)
    hi=max(np.max(values),0)
    extent=hi-lo
    for j,vals in enumerate(values):
        xs=np.arange(len(items))+.36*(j-.5)
        ax.bar(xs,vals,width=.34,color=palette[j],label=titles[j])
        for x,y in zip(xs,vals):
            ax.text(x,y+(.022 if y>=0 else -.085)*extent,f"{y:.1f}",ha="center",fontsize=8)
    ax.set_ylim(lo-.13*extent,hi+.32*extent)
    ax.axhline(0,lw=.8,color=ink)
    ax.set_xticks(range(len(items)),items,fontsize=9)
    ax.set_title(title,loc="left",weight="bold")
    ax.legend(ncol=2,frameon=False,fontsize=9,loc="upper center")
    ax.grid(axis="y",color="#e1e9ed",lw=.7)


fig,axes=layout("同一个物名，哪些提问变化会改写颜色选择？","48 个物体 × 中英两种名称 × 32 种条件。每次仅切换一个因素，分别在其余 16 种组合上配对。")
bars(axes[0],names,[[100*x["behavior"][k]["changed"]/1536 for k in factors] for x in res],"第一名改变比例（%）")
bars(axes[1],names,[[100*x["behavior"][k]["common"] for k in factors] for x in res],"分数变化中跨物名共同方向的能量占比（%）")
save(fig,"factors.png","内外焦点交换选择词，动词改写更换词对，格式更换分隔符，日光条件与通常条件比较，距离仅改 RoPE 相对位置。")
fig,axes=layout("固定物名 V，提问状态和 Q 各能恢复多少变化？","从 B8 到 B39 逐层干预。H 为末位初态，S 为前面问句传入的 K/V，Q 为每层末位的查询向量。数值为分数变化恢复率（%）。")
keys=["c1","c2","c4","c3","c5","c6","c7","f1","f2"]
labels_plot=["H","S","Q","HS","HQ","SQ","HSQ","H*","S*"]
for ax,title,r in zip(axes,titles,res):
    mat=np.array([[100*r["replay"][k]["recovery"][a] for a in keys] for k in factors])
    ax.imshow(mat,aspect="auto",cmap="BrBG",norm=TwoSlopeNorm(0,-100,100))
    ax.set_xticks(range(len(keys)),labels_plot)
    ax.set_yticks(range(5),names)
    for i in range(5):
        for j in range(len(keys)):
            ax.text(j,i,f"{round(mat[i,j])}",ha="center",va="center",fontsize=8,
                    color="white" if abs(mat[i,j])>53 else ink)
    ax.set_title(title,loc="left",weight="bold")
save(fig,"causal.png","前七列按指定来源钳制 Q，* 为放开 Q 自然重算。0 表示与原状态误差相同，负值表示误差增大。位置行仍保留受体旋转后的物名 K。")
fig,axes=layout("跨语言的 V 替换与未见物体的竞争边界预测","左图仅看五种外部焦点条件。右图在两套不同问法之间迁移，预测 11 色中标注色相对最强对手的分差。")
bars(axes[0],["物名 V 置零","同物译名","同色错物"],[[100*x["donor"]["outer"]["costs"][k] for k in ["zero","true","wrong"]] for x in res],"去标注色的 RMS 误差 × 100，越低越好")
bars(axes[1],["只看物名","只看问法","相加","加入交互"],[[100*x["prediction"][k]["marginR"] for k in ["h8_name","tail","h8_add","h8_joint"]] for x in res],"相对旧均值的分差平方误差降幅（%）")
save(fig,"transfer.png","提前预测只用训练集分数和确认集 hs[8] 的物名状态与指定问法条件，标注色只在评分时使用。")

