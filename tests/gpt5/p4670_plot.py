"""Descriptive comparison of existing P4664 and P4669 results."""
import os
from p4670_review import OUT, ROOT, check_write, read

check_write(OUT, 16 << 20)
os.environ["MPLCONFIGDIR"] = str(ROOT / "tests/gpt5_temp/p4670_mpl")
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

ink = "#15344c"
teal = "#007875"
rust = "#ad471c"
mpl.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                     "text.color": ink, "font.size": 11, "ytick.color": ink,
                     "axes.titlecolor": ink})
data = read(OUT / "review.json")
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
fig.subplots_adjust(left=.12, right=.97, top=.79, bottom=.145, hspace=.66, wspace=.44)
fig.text(.038, .924, "同一套参数在读什么？", fontsize=20, weight="bold")
fig.text(.04, .857, "上排为干预后的分数变化，下排为真实答对或救回的次数。每幅图只在本组内比较。", fontsize=11)
fig.text(.68, .929, "■  Qwen3-14B", color=teal, weight="bold")
fig.text(.84, .929, "■  GLM-4-9B", color=rust, weight="bold")


def draw(ax, title, labels, extract):
    ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=12)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0, 1.23)
    ax.set_xticks([])
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_ylim(len(labels)-.5, -.5)
    for model, color, offset in [("qwen", teal, -.18), ("glm", rust, .18)]:
        for i, (value, text) in enumerate(extract(data[model])):
            ax.barh(i+offset, 1, .265, color="#edf2f5")
            ax.barh(i+offset, value, .265, color=color)
            ax.text(1.03, i+offset, text, color=color, va="center", fontsize=10)


def percent(values):
    return [(x, f"{x:.1%}") for x in values]


def pairs(model):
    return [(x["both"]/x["n"], f'{x["both"]}/{x["n"]}')
            for x in model["pair_accuracy"].values()]


def rescue(model):
    return [(r["saved"][0]/r["lost"][0], f'{r["saved"][0]}/{r["lost"][0]}')
            for r in (model["unknown_correct"], model["unknown_wrong"])]


draw(axes[0,0], "恢复哪些位置能降低误差？  P4664", ["末词 is", "属性词 color", "五个提问位置"],
     lambda m: percent(m["position"]))
draw(axes[0,1], "抹平末位后还保留多少花叶差？  P4669", ["B20", "B28", "B34"],
     lambda m: percent(m["mid"]))
draw(axes[1,0], "花色与叶色同时答对  ·  33 株 × 4 条件", ["真实物名", "隐去物名"], pairs)
draw(axes[1,1], "B28 五群救回次数 / 原先答对后受损次数", ["无名也对", "无名答错"], rescue)
fig.text(.038, .062, "右下按同题无名结果分组。两模型在第一组各救回 15 次，全部是叶色。第二组共涉及受损植物 10 株和 8 株。",
         fontsize=10)
fig.text(.038, .021, "P4670 旧数据复核  ·  左上为 38 物 usual 问法，右上为 98 株主模板，右下为 40 株有双标签植物。各问法重复计次。",
         color="#466276", fontsize=9)
fig.savefig(OUT / "review.png", dpi=155)
