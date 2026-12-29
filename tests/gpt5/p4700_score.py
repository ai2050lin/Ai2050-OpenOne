"""P4700 frozen endpoints, grouped intervals and row-level decisions."""
from p4700_predict import *
from p4694_mechanism import assessment,gap,win
import json
groups=read(R/'groups.json')
n=len(groups)
W=np.vstack([np.ones(n),np.random.default_rng(4700).multinomial(n,np.ones(n)/n,size=4000)])
def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def accum(v):return W@np.asarray(v).reshape(n,-1).sum(1)
def avg(v):return accum(v)/v.size
def sq(x):return np.sum(x*x,axis=-1)
def dot(x,y):return np.sum(x*y,axis=-1)
def err(x):return abs(margins(x)).mean(1)
def l2(x):return np.sqrt(sq(x))
def rowstats(a):
    x=center(a['base']);i=np.arange(len(x))
    g=i//32;f=i//4%8
    choose=(f//4==f//2%2)
    anchor=win(a['cal'])[5*g+4]
    target=win(a['cal'])[5*g+i%4]
    elig=anchor!=target
    correct=win(x)==np.where(choose,target,anchor)
    other=win(x)==np.where(choose,anchor,target)
    return x,i,choose,elig,correct,other
def mechanism(a):
    x,i,first,keep,correct,other=rowstats(a)
    stat={}
    stat['gate']={}
    for key,mask in [('all',keep),('focal',keep&first),('anchor',keep&~first)]:
        stat['gate'][key]=dict(n=int(mask.sum()),correct=int((correct&mask).sum()),wrong=int((other&mask).sum()),
           excess=ci(accum(mask*(correct.astype(float)-other))/accum(mask)))
    d=x[i^8]-x
    val={}
    for lab in ('cue_all','layout_all','both_all','style_all','transfer_all','cue_last','cue_first3','layout_last','layout_first3'):
        val[lab]=accum(dot(center(a[lab+'_base'])-x,d))/accum(sq(d))
    for src in ('cue','layout'):
        val[src+'_interaction']=val[src+'_all']-val[src+'_last']-val[src+'_first3']
        for ref in ('both','style'):
            val[src+'_vs_'+ref]=val[src+'_all']-val[ref+'_all']
    val['transfer_vs_style']=val['transfer_all']-val['style_all']
    stat['transfer']={k:ci(v)for k,v in val.items()}
    stat['pass']=bool(stat['gate']['all']['excess'][1]>0 and all(stat['transfer'][k][1]>0 for k in val if '_vs_' in k))
    def current(s):
        return center(a[s+'dynamic'])-center(a[s+'base'])
    y=current('')
    def read(s=''):
        effect=current(s)
        amplitude=sq(effect)
        diff=sq(center(a[s+'end12'])-center(a[s+'dynamic']))-sq(center(a[s+'end6'])-center(a[s+'dynamic']))
        power=[avg(amplitude[m])for m in (first,~first)]
        w=[accum(diff[m])/accum(amplitude[m]) for m in (first,~first)]
        return dict(first=ci(power[0]),anchor=ci(power[1]),gap=ci(power[0]-power[1]),
                    Wfirst=ci(w[0]),Wanchor=ci(w[1]),Wdiff=ci(w[0]-w[1]))
    stat['window']={k:read(k)for k in ('','cue_all_','layout_all_')}
    panel={}
    for lab in ('cue_all','layout_all','both_all','style_all','transfer_all','cue_last','cue_first3','layout_last','layout_first3'):
        change=current(lab+'_')-y
        panel[lab]=ci(accum(dot(change,y[i^8]-y))/accum(sq(y[i^8]-y)))
    stat['Vtransfer']=panel
    return stat
def prediction(a,b,mask):
    base=center(a['base']);h=b['jointBase']
    sub=lambda v:v[mask]
    row=lambda z:np.repeat(sub(z),3,axis=0)
    def dst(v):return np.stack([v[np.arange(len(base))^k] for k in (1,2,3)],1)[mask].reshape(-1,11)
    def cat(z):return np.stack([sub(m)for m in z],1).reshape(-1,11)
    def est(key):return cat([b[key+str(i)] for i in (1,2,3)])
    x=row(base);p=row(h);d=dst(h);y=dst(base)
    z=cat([center(a[k])for k in ('dynamic','donor2','donor3')])
    u=est('joint')
    low=gap(y)<=1
    natural={}
    for k in ('eBase','h8Base','jointBase','prior'):
        e=err(sub(base-b[k]))
        natural[k]=dict(mae=e.mean(),gain=ci(avg(e-err(sub(base-h)))),winner=int((win(sub(base))==win(sub(b[k]))).sum()))
    change=z-y;delta=u-d
    strength=abs(l2(change)-l2(delta))
    res=dict(n=int(mask.sum()),low=int(low.sum()),natural=natural,
        norm=l2(change).mean(),estimated=l2(delta).mean(),normMAE=strength.mean(),
        normGain=ci(avg(l2(change)-strength)),zero=err(change).mean(),deltaMAE=err(change-delta).mean(),
        gain=ci(avg(err(change)-err(change-delta))),methods={})
    for label,v in [('donor',d),('add',est('add')),('joint',u),('embed',est('e')),('h8',est('h8'))]:
        start=row(b[{'embed':'eBase','h8':'h8Base'}.get(label,'jointBase')])
        source=dst(b[{'embed':'eBase','h8':'h8Base'}.get(label,'jointBase')])
        res['methods'][label]=dict(mae=err(z-v).mean(),gain=ci(avg(err(z-v)-err(z-u))),
            all=assessment(x,y,z,start,source,v,np.ones(len(x),bool)),low=assessment(x,y,z,start,source,v,low))
    return res
def cases(tag,a,b,doc):
    x,i,first,keep,correct,other=rowstats(a)
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as file:
        for r in i.tolist():
            for k in (1,2,3):
                dest=r^k
                vec=[a['base'][r],a['base'][dest],a[['','dynamic','donor2','donor3'][k]][r],b['jointBase'][r],b['jointBase'][dest],b['joint'+str(k)][r]]
                names=[colors[v.argmax()]for v in vec]
                item=dict(model=tag,row=r,donor=dest,input=doc['rows'][r]['text'],source=doc['rows'][dest]['text'],targetFirst=bool(first[r]),
                        eligible=bool(keep[r]),agrees=bool(correct[r]),winners=names,gap=float(gap(np.array([vec[1]],float))[0]),
                        strict=bool(names[0]!=names[2]and names[0]==names[3]and names[2]==names[5]),
                        third=len(set(names[:3]))==3,signal=len(set(names[3:]))==3,
                        delta=float(l2(center(np.stack(vec))[2]-center(np.stack(vec))[1])),estimate=float(l2(vec[5]-vec[4])))
                file.write(json.dumps(item,ensure_ascii=False)+'\n')
def score(tag):
    out=R/tag[0]
    for f,digest in read(out/'done.json').items():assert sha(out/f)==digest
    a=np.load(out/'arms.npz');b=np.load(out/'blind.npz')
    role=rowstats(a)[2]
    v=dict(causal=mechanism(a),focal=prediction(a,b,role),anchor=prediction(a,b,~role))
    write(R/f'{tag}_stats.json',v)
    cases(tag,a,b,read(R/f'{tag}.json'))
    print(tag,v['causal']['gate'],v['causal']['pass'])
    for key in ['transfer','Vtransfer']:print(key,{k:round(r[0],3)for k,r in v['causal'][key].items()})
    print({k:round(x,4)for k,x in v['focal'].items()if isinstance(x,float)})
    for k in ['joint','donor','add']:print(k,v['focal']['methods'][k]['low'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
