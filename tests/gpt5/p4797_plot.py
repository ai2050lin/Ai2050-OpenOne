from p4797_map import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4797')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

g=load_cases();st=read(R/'stats.json');m=read(R/'map.json')
fig=plt.figure(figsize=(13,6),dpi=160)
fig.text(.045,.906,'果皮与果肉  /  同一物名下的读取与竞争',weight='bold',fontsize=18)
fig.text(.045,.845,'GLM-4-9B   ·   P4797      23 个物体根名，38 组问法，每组分别询问果皮和果肉。重复问法不独立。',fontsize=11)
a,b,c=[fig.add_axes([left,.245,.235,.465])for left in [.09,.425,.75]]
for ax in [a,b,c]:ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='x',color='#e3e9ed')
def draw(ax,title,labels,vals,lim,fmt,colors):
    ax.barh(np.arange(len(vals)),vals,color=colors,height=.54)
    ax.set_yticks(np.arange(len(vals)),labels);ax.invert_yaxis();ax.set_xlim(*lim)
    ax.set_title(title,loc='left',pad=18,fontsize=12)
    for i,x in enumerate(vals):ax.text(max(x,0)+.022*(lim[1]-lim[0]),i,format(x,fmt),va='center')
    ax.axvline(0,color='#9cabb8',lw=.8)
blue='#3473ac';teal='#198575';rust='#c05735';gray='#849ead'
draw(a,'01   荔枝果皮的全词表分差',['原样','换 Q','换 L','同时换'],[g[46][k]['margin']for k in ['natural','q','l','ql']],(-.28,1),'+.3f',[blue,rust,teal,teal])
a.set_xlabel('红色减去最强对手（logit）',labelpad=10)
draw(b,'02   Q 与其他位置的作用反向',['H15','H6','H9','H12'],[m['all']['head'][str(h)]for h in (15,6,9,12)],(0,41),'d',[teal]*4)
b.set_xlabel('每头 38 组，按皮到肉单向计数',labelpad=10)
draw(c,'03   受损后只恢复四头',['救回','新增损伤','对照救回','对照损伤'],[st['summary']['all']['arms'][k][metric]for k in ['only','onlyCtrl']for metric in ['rescue','harm']],(0,12),'d',[teal,rust,gray,gray])
c.set_xlabel('28 条受损，48 条原先仍答对',labelpad=10)
fig.text(.045,.055,'反例    西瓜果肉原答 red。撤去多层物名读取后答 white，补回中文别名的 V 后答 pink，未恢复原色。',fontsize=11)
fig.savefig(R/'route.png')
