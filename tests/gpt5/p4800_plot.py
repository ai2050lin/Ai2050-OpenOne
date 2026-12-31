from p4800_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4800')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})


def get(name):
    return [r for r in csv.DictReader((atlas/(name+'.csv')).open(encoding='utf-8-sig'))if r['panel']=='exact']
x={r['L']:r for r in get('competition')}
y={r['path']:r for r in get('rival_counts')}
fig,axes=plt.subplots(1,2,figsize=(13,6),dpi=156)
fig.subplots_adjust(left=.14,bottom=.25,top=.715,right=.965,wspace=.47)
fig.text(.04,.901,'换入第三色后，分数会偏移，但答色很少跟随供体',fontsize=18,weight='bold')
fig.text(.04,.834,'GLM-4-9B  /  非苹果、非瓜类  /  47 条等长受体  ×  两个异色来源  /  自由生成',fontsize=11,color='#496477')
for a in axes:a.set_xticks([]);a.invert_yaxis();a.tick_params(length=0,pad=10)
a=axes[0];a.set_yticks(range(4),['仅 H6','仅 H22','两头联合','等幅对照头']);a.set_xlim(0,.56)
a.set_title('两种供体的平均分差变化  ·  logit',loc='left',pad=18,fontsize=12)
for i,k in enumerate(('h6A','h22A','AA','ctrlA')):
    h=float(x[k]['logitPreference'])
    a.barh(i,h,color=['#376898','#376898','#117975','#869bad'][i],height=.52)
    a.text(h+.012,i,f'{h:+.3f}',va='center',weight='bold')
a=axes[1];a.set_yticks(range(4),['仅 H6','仅 H22','两头联合','等幅对照头']);a.set_xlim(0,10)
a.set_title('生成错误中，几次选了原第二名？',loc='left',pad=18,fontsize=12)
for i,k in enumerate(('h6','h22','both','ctrl')):
    h=int(y[k]['wrong']);v=int(y[k]['second'])
    a.barh(i,h,color='#dce5ed',height=.52);a.barh(i,v,color='#b55d37',height=.52)
    a.text(h+.2,i,f'{v} / {h}',va='center',weight='bold')
fig.text(.04,.137,'左侧按 47 条题比较两次换源的候选分差。右侧分母是 94 次换源中答色错误的次数，橙色为首片转向原第二名。',fontsize=10)
fig.text(.04,.075,'双头联合的 8 次错误里，只有 2 次答出供体色。没有受体连续跟随两种供体。原排名分析为事后复核。',fontsize=10,color='#52657c')
fig.savefig(R/'competition.png')
