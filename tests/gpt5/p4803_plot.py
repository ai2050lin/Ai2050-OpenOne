from p4803_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4803')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})



def table(k):return list(csv.DictReader((atlas/(k+'.csv')).open(encoding='utf-8-sig')))
def checks():
    f=np.load(R/'base/trace.npz');out=[]
    for key in [k for k in f.files if re.fullmatch('h[0-9]+',k)and k!='h0']:
        x=f[key][1].astype(float)
        for lang in ('en-en','en-zh'):
            pairs=[r for r in table('crossed')if r['cat']=='1'and r['lang']==lang]
            i,h,s,t=[np.array([int(r[z])for r in pairs])for z in 'ihst']
            allow=np.array([[not {p['a'],p['b']}&{q['a'],q['b']} for q in pairs]for p in pairs])
            for m in [-1,0,32]:
                y=x.copy()
                if m>=0:
                    y[:,np.argsort(-x.std(0))[:m]]=0
                    y/=np.linalg.norm(y,axis=1,keepdims=True)
                a,c=y[i]-y[h],y[s]-y[t]
                mat=(a@c.T)/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(c,axis=1))
                v=mat.diagonal()
                if m<0:assert np.allclose(v,[float(p[key])for p in pairs])
                out.append(dict(layer=int(key[1:]),lang=lang,drop=m,n=len(pairs),mean=v.mean(),positive=int((v>0).sum()),absolute=abs(v).mean(),otherAbs=abs(mat[allow]).mean()))
    save(atlas/'robust.csv',out);return out
def plot():
    out=checks()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(16,7.4),gridspec_kw={'width_ratios':[1.35,1,1.05]})
    fig.subplots_adjust(left=.05,right=.97,top=.74,bottom=.23,wspace=.42)
    navy='#183852';teal='#097E77';red='#AE472E';slate='#8195A9'
    def line(x,y,t,**kw):fig.text(x,y,t,**kw)
    line(.045,.902,'同色物体的差异可跨表达保留，候选群回填却未显示同物优势',size=21,weight='bold')
    line(.045,.833,'P4803   /   GLM-4-9B-Chat-HF     •     左图为事后配平的自然状态    |    中图为独立消融    |    右图为 B35 双阻断后的完整生成',size=12,color='#486178')
    for ax,title in zip([a,b,c],['01   末位物体差异的平均余弦','02   颜色整答损伤数 / 195','03   配对救回数 / 29']):
        ax.set_title(title,loc='left',pad=16,size=13);ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
    for lang,col,lab in [('en-en',navy,'英语异问 96 对'),('en-zh',teal,'英语与中文 18 对')]:
        v=sorted([r for r in out if r['lang']==lang and r['drop']==-1],key=lambda r:r['layer'])
        a.plot([r['layer']for r in v],[r['mean']for r in v],'-o',color=col,label=lab,lw=2.4)
    a.axvspan(20,26,color='#E0EBED',alpha=.6);a.set_ylim(0,.86);a.set_xticks([4,8,14,20,26,30,36,39]);a.grid(axis='y',alpha=.2)
    a.legend(loc='upper left',frameon=False);a.set_xlabel('hs 层号   ·   hs[0] 末位差为零，余弦无定义',labelpad=13)
    val={r['arm']:int(r['loss'])for r in table('panels')if r['panel']=='color'}
    y=np.arange(5);keys=['value','within','template','core','all']
    for x,cols,tag,tint in [(y-.18,keys,'候选',teal),(y+.18,['ctrlV','ctrlI','ctrlF','ctrlCore','ctrlAll'],'等幅对照',slate)]:
        z=b.barh(x,[val[k]for k in cols],.32,label=tag,color=tint);b.bar_label(z,padding=4)
    b.set_yticks(y,['颜色 V','个体 I','问法 F','V + I','全部']);b.set_xticks([]);b.set_xlim(0,8);b.invert_yaxis();b.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.2))
    cp=[r for r in table('paired')if r['panel']=='color'and r['test'].startswith('joint')and r['sample']=='damaged']
    z=c.barh([0,1,2],[int(cp[0]['left']),int(cp[0]['right']),int(cp[1]['right'])],color=[teal,navy,slate],height=.52)
    c.set_yticks(range(3),['同物异问','同色异物','异色异物']);c.bar_label(z,padding=5,size=13);c.set_xlim(0,7);c.set_xticks([]);c.invert_yaxis()
    c.set_xlabel('同物与同色异物的独有救回为 1 比 2',labelpad=16)
    line(.045,.105,'反例   /   甜玉米    黄色 → B35 阻断后绿色 → 回填同物异问仍为绿色，回填同色杨桃恢复黄色。',size=12,color=red,weight='bold')
    line(.045,.045,'范围   /   左图有重复物体。右图只计原先受损且供体可配的题。新增主样本 45 题消融 V + I 后无整答损伤，无法估计主救援率。',size=11)
    fig.savefig(R/'competition.png',dpi=156);plt.close(fig)
if __name__=='__main__':plot()
