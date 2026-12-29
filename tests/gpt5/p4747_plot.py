"""Offline static scientific exhibits, no client integration."""
from p4747_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4747')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
palette=['#087166','#B35427','#335393']

data=[read(R/f'{tag}_chain.json')['subsets']['main']for tag in MODELS]
fig,ax=plt.subplots(1,3,figsize=(13.4,5.3))
fig.subplots_adjust(left=.065,right=.977,top=.74,bottom=.24,wspace=.33)
fig.text(.053,.921,'前八层的物名信息，能通过预测写入恢复多少？',fontsize=17,weight='bold')
fig.text(.053,.85,'各模型 384 组同色物体  ·  左、中图均以禁回看产生的自然分差误差为 100%  ·  右图为同剂量正负平均',fontsize=10)
for j,a in enumerate(ax):
    a.set_axisbelow(True);a.grid(axis='y',color='#dce3e7');a.tick_params(length=0,pad=6)
    for side in ['bottom','left']:a.spines[side].set_color('#96aabc')
    a.set_xticks(range(3),['Qwen','GLM','Llama'])
    a.set_title(['阻断后，哪些写入恢复了分差？','更换预测来源，额外恢复多少？','等能量干预造成的分差误差'][j],loc='left',fontsize=11.5,pad=13)
    if j==0:
        fields=[17,20,19,18];leg=['只补共同写入','阻断预测','自然预测','真实写入']
        seq=[[100*(1-d['E'][i]/d['E'][16]) for d in data] for i in fields]
        colors=['#94a5b6','#b35a2a','#147469','#384e80']
    elif j==1:
        fields=[21,22,19];leg=['只补注意力差','只补 MLP 差','自然预测']
        seq=[[100*(d['E'][20]-d['E'][i])/d['E'][16] for d in data]for i in fields]
        colors=['#b35a2a','#476c9c','#147469']
    else:
        leg=['候选窗口','相邻窗口','候选随机','相邻随机']
        seq=[[d['matched'][i]for d in data]for i in [0,2,1,3]]
        colors=['#147469','#b35a2a','#70b5a7','#dba16b']
    width=.82/len(seq)
    for k,arr in enumerate(seq):
        a.bar(np.arange(3)+width*(k-(len(seq)-1)/2),arr,width=width*.91,label=leg[k],color=colors[k])
    if j<2:a.yaxis.set_major_formatter(lambda x,_:f'{x:g}%')
    a.legend(ncol=2,fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,-.134),frameon=False)
    a.axhline(0,color='#718492',lw=.6)
fig.text(.054,.036,'中图以阻断预测为对照，只改变预测器读取的物名状态。所有恢复率衡量 55 个分差的均方误差，不能换算成识别正确率。',fontsize=9.5)
fig.savefig(R/'joint.png',dpi=140)
