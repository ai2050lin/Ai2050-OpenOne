from p4799_lock import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4799')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

def rows(file):
    return {r['arm']:r for r in csv.DictReader((atlas/(file+'.csv')).open(encoding='utf-8-sig'))if r['panel']=='different'}
r=rows('effects');f=rows('follow_effects');s=read(R/'specificity.json')
fig,ax=plt.subplots(1,2,figsize=(13,6),dpi=155)
fig.subplots_adjust(left=.162,bottom=.22,top=.72,right=.978,wspace=.57)
fig.text(.035,.905,'B36 的救援能力取决于损伤发生在哪里',fontsize=19,weight='bold')
fig.text(.035,.835,'GLM-4-9B   /   新问法 63 对皮肉异色知识   /   左图按受损题计，右图按等长配对题计',fontsize=11,color='#486278')
def bars(a,labels,vals,limit,cols):
    a.set_xlim(0,limit);a.set_yticks(range(len(labels)),labels);a.invert_yaxis()
    a.set_xticks([]);a.tick_params(length=0,pad=10)
    for i,v in enumerate(vals):
        a.barh(i,limit,height=.48,color='#eff3f6')
        a.barh(i,v,height=.48,color=cols[i])
        a.text(v+.22,i,str(v),va='center',weight='bold')
ax[0].set_title('撤去 16 个单元后，11 条损伤救回多少？',loc='left',pad=17,fontsize=12)
bars(ax[0],['全群原值','仅 9884 原值','仅 9884 错部位','仅 9884 旧均值','等幅 13001','等幅 1799','仅 9884 反号'],[int(z['saved'])for z in [r['replay']]+[f[k]for k in 'keep0 keepWrong keepMean keepOther'.split()]+[rows('adjust_effects')['plus0'],f['keepFlip']]],12,['#284d79','#147e77','#147e77','#147e77','#889cb0','#889cb0','#b65037'])
ax[1].set_title('换入物名 V 后，120 条中几条答出异色？',loc='left',pad=17,fontsize=12)
bars(ax[1],['十头 · 异色源','十头 · 同色源','H6 · 异色源','H6 · 同色源','其余九头 · 异色源','十头后复原 B36','仅替换 B36 群'],[s['headsall']['sd'],s['headsall']['ss'],s['B26all']['sd'],s['B26all']['ss'],int(f['skip26']['transfer']),int(f['fixSD']['transfer']),s['B36all']['sd']],9,['#27547d','#91a5b5','#27547d','#91a5b5','#27547d','#147e77','#147e77'])
fig.text(.035,.113,'同色源也按异色供体的颜色计数。H6 指 B26/H6。左图未计新增损伤，错部位单补另伤 3 条。',fontsize=10)
fig.text(.035,.058,'P4799   /   9884 与逐头结果为事后探索。独立主检仅 1 个受损家族，不能确认身份专属路径。',fontsize=10,color='#55687a')
fig.savefig(R/'route.png')
