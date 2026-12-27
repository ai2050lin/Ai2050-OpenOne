from p4672_panel import B, ROOT, read, np, models, csv
import os
os.environ["MPLCONFIGDIR"]=str(ROOT/"tests/gpt5_temp/p4672_mpl")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ink="#17364b"
teal="#07756a"
rust="#b5491b"
palette=[teal,rust]
titles=["Qwen3-14B","GLM-4-9B"]
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
    "text.color":ink,"axes.titlecolor":ink,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#c1ccd7","xtick.color":ink,"ytick.color":ink,"axes.unicode_minus":False})
stats=read(B/"results.json")
extra=read(B/"extra.json")
cases=list(csv.DictReader((B/"cases.csv").open(encoding="utf-8-sig")))
summary=[stats[k]["arms"]["new_same"] for k in models]


def layout(title,sub):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.07,right=.97,bottom=.21,top=.72,wspace=.29)
    fig.text(.035,.9,title,fontsize=17,weight="bold")
    fig.text(.035,.81,sub)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e9ed",lw=.7)
    return fig,axes


def save(fig,file,note):
    fig.text(.035,.045,note,fontsize=9)
    fig.savefig(B/file,dpi=145)
    plt.close(fig)


fig,axes=layout("同样回答白色，换了提问对象，哪一份 V 更接近原始计算？",
    "固定接收者的物名 K，等幅替换 V。去掉白色后计算其余十色的分数误差，数值越小越接近原模型。")
cmap=LinearSegmentedColormap.from_list("err",["#08776c","#d7f0ea","#fff2de","#de8a54"])
for tag,ax,name in zip(models,axes,titles):
    table=[]
    for i,noun in enumerate(["spacesuit","space shuttle"]):
        r,=[x for x in cases if x["model"]==tag and x["name"]==noun and x["frame"]=="0"]
        assert r["orig"]==r["own"]==r["other"]=="white"
        vals=[float(r["trueErr"]),float(r["sameErr"])]
        table.append(vals if i==0 else vals[::-1])
    ax.imshow(table,cmap=cmap,vmin=.3,vmax=1.55,aspect="auto")
    ax.grid(False)
    ax.set_yticks([0,1],["问宇航服","问航天飞机"])
    ax.set_xticks([0,1],["取「宇航服」的 V","取「航天飞机」的 V"])
    ax.set_title(name,loc="left",weight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{table[i][j]:.3f}",ha="center",va="center",fontsize=16,weight="bold",
                    color="white" if table[i][j]<.56 else ink)
save(fig,"example.png","英文提问，中文供体，第一种问法。双向配对为事后复核，共 74 对物体、234 个问法与语言组合，两模型同时双向偏好真名 136 组。")

fig,axes=layout("新类别中，真译名更能恢复其余十色的竞争分数",
    "27 个主题 · 154 个中英名称对 · 2 种新问法。左图为同色对照，右图比较共享参数计算前后的名称相似度。")
ax=axes[0]
for j,tag in enumerate(models):
    xs=np.arange(4)+.36*(j-.5)
    vals=[summary[j]["costs"][k] for k in ["own","other","random","zero"]]
    ax.bar(xs,vals,width=.34,color=palette[j],label=titles[j])
    for x,y in zip(xs,vals):
        ax.text(x,y+.04,f"{y:.2f}",ha="center",fontsize=9)
    dep=[0,4,8,14,20,28]
    for col in [0,1]:
        axes[1].plot(dep,[extra[tag][str(k)][col] for k in dep],["o-","s--"][col],color=palette[j],
                     lw=2,label=titles[j]+[" 整名"," 末位"][col])
ax.set_ylim(0,2.3)
ax.set_xticks(range(4),["真译名","同色错物","随机方向","物名 V 置零"])
ax.set_title("十色 RMS 误差  ·  越小越接近原模型",loc="left",weight="bold")
ax.legend(ncol=2,frameon=False,fontsize=9)
axes[1].set_title("真译名比同色错物高出的余弦相似度",loc="left",weight="bold")
axes[1].set_xticks(dep)
axes[1].set_xlabel("HiddenState 层号")
axes[1].set_ylim(-.01,.46)
axes[1].legend(ncol=2,frameon=False,fontsize=8.5,loc="upper left")
save(fig,"effects.png","两图均按主题等权。右图是自然计算中的表征相似度，按问法中心化。左图从 B8 到 B39 逐层干预末位的直接读取。")

fig,axes=layout("提前预测竞争边界，整名与末词片表现接近",
    "只用 P4671 日常物体训练。预测标注色相对最高竞争色的分差，以及十一种颜色中原模型选出的第一名。")
keys=["mean","char","name0","name4","name8","last"]
for plot,field in enumerate(["R","winner"]):
    ax=axes[plot]
    for j,tag in enumerate(models):
        vals=[100*stats[tag]["forecast"][k][field] for k in keys]
        xs=np.arange(len(keys))+(j-.5)*.38
        ax.bar(xs,vals,width=.35,color=palette[j],label=titles[j])
        for x,y in zip(xs,vals):
            ax.text(x,y+1 if y>=0 else y-3.9,f"{y:.1f}",ha="center",fontsize=8)
    ax.set_xticks(range(len(keys)),["旧均值","词形","嵌入","整名 h4","整名 h8","末片 h8"],fontsize=9)
    ax.axhline(0,lw=.8,color=ink)
    ax.set_ylim([(-25,36),(0,58)][plot])
    ax.set_title(["分差平方误差较旧均值下降（%）","赢家一致率（%）"][plot],weight="bold",loc="left")
    ax.legend(frameon=False,ncol=2,fontsize=9)
save(fig,"prediction.png","新问法共 616 行，答案只在评分时使用。整名预测对同一名称的两个问尾给出相同结果。GLM 的均值基线偏向白色。")

