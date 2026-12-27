from p4674_metrics import *
import os
os.environ["MPLCONFIGDIR"]=str(ROOT/"tests/gpt5_temp/p4674_mpl")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
ink="#17354a"
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":11,"text.color":ink,
    "axes.titlecolor":ink,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#c1ccd7",
    "xtick.color":ink,"ytick.color":ink,"axes.unicode_minus":False})
results=[read(B/(tag+"_results.json")) for tag in models]
titles=["Qwen3-14B","GLM-4-9B"]
palette=["#13766d","#a84c19"]


def compare(filename,title,sub,labels,metrics,legends,footer):
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    fig.subplots_adjust(left=.145,right=.95,top=.72,bottom=.23,wspace=.47)
    fig.text(.025,.90,title,weight="bold",fontsize=17)
    fig.text(.025,.819,sub,fontsize=10.5)
    for ax,res,name in zip(axes,results,titles):
        ax.set_title(name,fontsize=12,weight="bold")
        ax.grid(axis="x",alpha=.2)
        ax.axvline(0,color=ink,linewidth=.6)
        ax.set_axisbelow(True)
        y=np.arange(len(labels))
        lo,hi=-1,1
        for j,get in enumerate(metrics):
            values=np.array(get(res))*100
            lo=min(lo,values.min())
            hi=max(hi,values.max())
            pos=y+(j-.5)*.36
            ax.barh(pos,values[:,0],height=.30,label=legends[j],color=palette[j])
            ax.hlines(pos,values[:,1],values[:,2],linewidth=1,color=ink)
            ax.scatter(values[:,0],pos,s=12,color=ink)
        scale=hi-lo
        for j,get in enumerate(metrics):
            for p,(v,l,h) in enumerate(np.array(get(res))*100):
                label="0.0" if abs(v)<.05 else f"{v:.1f}"
                ax.text(max(0,h)+.025*scale,p+(j-.5)*.36,label,va="center",fontsize=9)
        ax.set_yticks(y,labels,fontsize=10)
        ax.set_xlim(lo-.045*scale,hi+.21*scale)
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.071),frameon=False,ncol=2)
    fig.text(.025,.034,footer,fontsize=9.5)
    fig.savefig(B/(filename+".png"),dpi=140)
    plt.close(fig)


arms=["switch","both","delta","far_delta","alias_delta"]
labels=["同物换焦点","配对物整换","配对物差分","跨组物差分","同物译名差分"]
for measure,title in [("R","切换内外焦点时，借用另一物体的提问状态能恢复多少变化？"),
                      ("relative","扣除同一问法的共同变化后，还能恢复个体差异吗？")]:
    compare(measure,title,"以同一物名切换内外问题的十一色分数变化为目标，两个方向合计 640 行。横轴为平方误差恢复率（%）。",
            labels,[lambda r,m=m:[r["arms"][arm+"_"+m][measure] for arm in arms] for m in ["hold","free"]],
            ["逐层固定原查询 Q","逐层重算 Q"],"细线为 40 组物体重采样的 97.5% 区间。负值表示误差超过保留原答案。分数恢复包含模型原有错误。")
keys=["h8_name","h8_add","h8_joint","h8_focus"]
compare("forecast","从浅层预测新物体和新问题的颜色竞争","横轴为误差降低比例（%）。颜色边界相对训练总均值，交互项相对零交互。所有预测均在 B8 前封存。",
        ["仅用物名","物名与问法相加","物名预测交互","焦点位置预测"],
        [lambda r,m=m:[r["prediction"][key][m] for key in keys] for m in ["boundary","interact"]],
        ["正确色对最强竞争色的分差","去共同效应的交互项"],"只在评分时使用人工典型色。两问法中外问和内问各 160 个名称，按对象对重采样。")
