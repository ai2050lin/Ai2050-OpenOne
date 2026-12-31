"""P4764. Plot primary estimates and separately frozen Qwen cohorts."""
from p4764_score import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4764')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
  'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B'
fig=plt.figure(figsize=(13.6,8.3),facecolor='#F6F8FB')
def plot(x,y,w,h,title,series):
    a=fig.add_axes([x,y,w,h],facecolor='#F6F8FB')
    a.set_title(title,loc='left',color=ink,pad=13,fontsize=12)
    a.axvline(0,color='#8A99A7',lw=1)
    for j,(name,(m,lo,hi),c)in enumerate(series):
        a.plot([lo,hi],[j,j],lw=2.8,color=c,solid_capstyle='round')
        a.scatter([m],[j],s=42,facecolor=c,edgecolor='white',zorder=3)
        a.text(1.02,j,f'{m:+.4f}',transform=a.get_yaxis_transform(),va='center',color=c)
    a.set_yticks(range(len(series)),[s[0]for s in series]);a.set_ylim(len(series)-.55,-.55)
    a.tick_params(length=0,pad=7,colors=ink);a.grid(axis='x',linewidth=.5,alpha=.35)
    a.locator_params(axis='x',nbins=5)
db=read(R/'conclusion.json')
def subset(folder):return read(folder/'qwen_report.json')['pairs']['conflict']
q,e,h=[subset(d)for d in (R,R/'extension',R/'qualified')]
g=db['glm']['pairs']['prefix'];l=db['llama']['pairs']['instruction']
fig.text(.045,.935,'固定神经元群  /  输出相近时，哪些功能仍能区分？',weight='bold',size=20)
fig.text(.046,.89,'P4764    同一词或物体  ·  相同首选 ID、末位 ID 与位置  ·  首选概率差 ≤ 0.05    |    点为均值，线为 95% 区间，各图独立横轴，单位 nat',size=11)
s=[]
for name,r in [('原句',q),('短句 · 全错',e),('双侧答对',h)]:
    for side,tag,c in [('first','物体',teal),('second','标签',orange)]:
        if r['n']:s.append((f"{name} {r['n']} 对 · {tag}",r[side]['ci']['upGain'],c))
plot(.192,.565,.24,.236,'Qwen  /  补 Up 后原首选 log p 变化',s)
plot(.695,.565,.21,.236,'Qwen  /  同一干预的不同结果',[(n,r[side]['ci'][met],c)for n,r,side,met,c in [
 ('短句 · 标签 · 原首选',e,'second','upGain',teal),('短句 · 标签 · 题设答案',e,'second','upRef',orange),
 ('双侧答对 · 物体 · 题设',h,'first','upRef',teal),('双侧答对 · 标签 · 题设',h,'second','upRef',orange)]if r['n']])
plot(.192,.195,.24,.232,f"GLM  /  Text 与 Note · {g['n']} 对",[(a,g['mean'][k],c)for a,k,c in [('熵相对原样','entropy',teal),('熵相对匹配群','entropyCtrl',teal),('原文首片 log p','refGain',orange)]])
s=[(a,l[side]['ci']['literalCtrl'],c)for a,side,c in [('Copy','first',teal),('Define','second',teal)]]+[('Copy 减 Define',l['difference']['literalCtrl'],orange)]
plot(.695,.195,.21,.232,f"Llama  /  字面首片 log p · {l['n']} 对",s)
fig.text(.046,.10,'读图提示    Qwen 比较联合阻断与补回 Up，Llama 比较关目标群与关匹配群。GLM 关群后原文命中仍为 174/324。',fontsize=11)
fig.text(.046,.056,'每项不足 50 对仅作诊断。三个 Qwen 面板单独冻结，不能合并。首片命中不等于完整回答正确，补回原值不等于自主生成。',color='#536D80',fontsize=10)
fig.savefig(R/'paths.png',dpi=125)
