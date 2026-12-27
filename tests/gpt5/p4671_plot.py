from p4671_base import *
import os
os.environ["MPLCONFIGDIR"]=str(ROOT/"tests/gpt5_temp/p4671_mpl")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
ink="#15344c"
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
    "text.color":ink,"axes.titlecolor":ink,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#c1ccd7","xtick.color":ink,"ytick.color":ink,"axes.unicode_minus":False})
palette=["#047975","#b44817"]
titles=["Qwen3-14B","GLM-4-9B"]
res=[read(B/f"{tag}_results.json") for tag in models]
geo=[read(B/f"{tag}_geometry.json") for tag in models]
depths=["0","4","8","14","20","28"]
def figure(title,note):
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.4))
    fig.subplots_adjust(top=.80,bottom=.145,left=.085,right=.96,wspace=.25,hspace=.58)
    fig.text(.045,.924,title,weight="bold",fontsize=18)
    fig.text(.045,.863,note,fontsize=10.5)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e9ed",lw=.7)
    return fig,axes
def save(fig,name,note):
    fig.text(.045,.04,note,fontsize=9)
    fig.savefig(B/name,dpi=140)
    plt.close(fig)


fig,axes=figure("同色物体之间，换一个名字还剩下哪些差异？","同类、同色、异名等长供体  ·  上排为真名与错物的中心化余弦差，下排为替换物名后的输出误差")
for j,(title,r)in enumerate(zip(titles,res)):
    ax=axes[0,j]
    v=r["alias"]["object1_withinStrict"]
    for col,color,style,text in [(0,palette[0],"o-","完整物名均值"),(2,"#7354a2","^--","问句其余位置"),(3,palette[1],"s-","回答位置")]:
        ax.plot(depths,[v["cos"][d][col]for d in depths],style,color=color,label=text,lw=2)
    ax.set_title(title+"   ·   "+str(v["n"])+" 个方向",loc="left",weight="bold")
    ax.legend(frameon=False,fontsize=8,loc="upper left",ncol=2)
    ax.set_ylim(-.035,.6)
    ax.set_xlabel("HiddenState 层号")
    ax=axes[1,j]
    labels=["断读","真名","错物","真 K\\n错 V","错 K\\n真 V"]
    values=v["8"]["error"]
    ax.bar(range(5),values,color=["#8b9baa",palette[0],palette[1],palette[1],palette[0]],width=.62)
    for i,val in enumerate(values):ax.text(i,val+.03,f"{val:.2f}",ha="center",size=10)
    ax.set_xticks(range(5),[s.replace("\\n","\n") for s in labels])
    ax.set_ylim(0,max(values)*1.24)
    ax.set_title("从 hs[8] 开始改变末位读取  ·  十一色 RMS 误差",loc="left",weight="bold",fontsize=11)
save(fig,"routes.png","各层按名称和物体所属的日常物体面板中心化。柱图数值越小越接近原模型分数。颜色按 V 的来源标注，断读保留原问句。")
fig,axes=figure("物名如何影响颜色选择","上排按原材料类别留出预测简问的十一色分数，下排在 Select 问法中对三个位置组做交叉干预。")
for j,(title,r)in enumerate(zip(titles,res)):
    ax=axes[0,j]
    for k,(domain,label)in enumerate([("object","日常物体"),("flower","花色子集")]):
        y=[100*r["forecast"][domain][name]["reduction"] for name in ("lex","mean0","mean4","mean8")]
        ax.plot(["字形","嵌入","hs[4]","hs[8]"],y,["o-","s--"][k],color=palette[k],lw=2,label=label)
        for i,val in enumerate(y):ax.text(i,val+(1.6 if k==0 else -3.7),f"{val:.1f}",ha="center",color=palette[k],fontsize=9)
    ax.set_ylim(-20,50)
    ax.set_title(title+"  ·  相对均值的误差下降（%）",loc="left",weight="bold",fontsize=11)
    ax.axhline(0,lw=.8,color=ink)
    ax.legend(frameon=False,fontsize=9,loc="upper left")
    ax=axes[1,j]
    v=r["access"]["object_strict_2_1"]
    for k,d in enumerate(["8","20"]):
        x=np.arange(8)+(-.18 if k==0 else .18)
        ax.bar(x,v[d]["win"],width=.35,color=palette[k],label="从 hs["+d+"] 开始")
    ax.set_xticks(range(8),["无","N","I","NI","C","NC","IC","全读"])
    ax.set_ylim(0,370)
    ax.set_title("保留的直接读取位置与答对次数  ·  共 274 次",loc="left",weight="bold",fontsize=11)
    ax.legend(frameon=False,fontsize=9,ncol=2,loc="upper left")
save(fig,"access.png","N 物名　I 指令词　C 其余问句含标点。始终保留公共前缀和末位自身。下排限双名在两模型筛问答稳且胜无名的 137 个物体。")


import csv
with (B/"common.csv").open(encoding="utf-8-sig")as f:
    pairs=list(csv.DictReader(f))
x,y=np.array([[float(r[k+"Gap"])for k in models]for r in pairs]).T
fig,axes=plt.subplots(1,2,figsize=(11.7,5.4))
fig.subplots_adjust(left=.085,right=.96,wspace=.28,top=.76,bottom=.21)
fig.text(.035,.91,"去掉正确颜色后，还能辨认同一个物体吗？",weight="bold",fontsize=18)
fig.text(.035,.834,"两模型共同的 175 个方向，横纵轴为同色错物误差减真别名误差。正值表示真别名更接近原始十色分数。")
ax=axes[0]
for h in axes:
    h.grid(color="#e4ebef",lw=.6)
    h.set_axisbelow(True)
ax.axhline(0,color=ink,lw=.9)
ax.axvline(0,color=ink,lw=.9)
for mask,col,label in [(True,palette[0],"两模型都更近"),(False,palette[1],"其他")]:
    keep=((x>0)&(y>0))==mask
    ax.scatter(x[keep],y[keep],c=col,s=21,alpha=.72,label=label+"  "+str(keep.sum()))
ax.set_xlabel("Qwen3-14B")
ax.set_ylabel("GLM-4-9B")
ax.set_ylim(top=2.65)
ax.legend(fontsize=9,frameon=False,loc="upper left",ncol=2)
ax.set_title("直接替换 hs[8] 之后的物名 K/V",loc="left",weight="bold")
ax=axes[1]
summary=read(B/"common.json")
for j,t in enumerate(models):
    vals=[summary[t]["fit"][k]["R"]*100 for k in depths]
    ax.plot(depths,vals,["o-","s--"][j],color=palette[j],label=titles[j],lw=2)
ax.set_ylim(-4,21)
ax.axhline(0,color=ink,lw=.9)
ax.legend(frameon=False,ncol=2,loc="upper left",fontsize=9)
ax.set_title("用物名余弦差预测左图数值",loc="left",weight="bold")
ax.set_xlabel("HiddenState 层号")
ax.set_ylabel("相对训练均值的平方误差下降（%）")
fig.text(.035,.05,"事后探索，11 个类别。按索引选 35 组互不重复的物体对，其中 33 组在两模型上均为正。右图为按类别五折拟合。",fontsize=10)
save(fig,"common.png","")

