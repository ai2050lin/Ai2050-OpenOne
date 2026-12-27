"""Paired full-factorial contrasts. Bootstrap units are material pairs, never rows."""
from p4685_panel import *
from p4680_metrics import endpoint,weights
import csv
def col(rows,k):return np.array([r[k]for r in rows])
def ci(v):
    a=np.asarray(v,float).reshape(24,-1).mean(1)
    stats=weights(24)@a/24
    p=.025/12
    return [float(stats[0]),*np.quantile(stats[1:],[p,1-p,.025,.975]).tolist()]
def info(z,src,dst):
    a=endpoint(z,src,dst)
    j=np.arange(len(z))
    a['penalty']=np.maximum(0,z[j,a['third']]-z[j,src])
    a['hit']=a['win']==dst
    return a
def basic(z,src,dst):
    a=info(z,src,dst)
    return dict(n=len(src),original=int((a['win']==src).sum()),goal=int(a['hit'].sum()),blocked=int(a['blocked'].sum()),
                margin=float(a['margin'].mean()),lead=float(a['lead'].mean()),penalty=float(a['penalty'].mean()))
def emit(tag,name,fields):
    with (B/f'{tag}_{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(zip(*fields.values(),strict=True))
def load(tag,dose=False):
    root=B/(tag[0]+('i' if dose else ''))
    manifest=read(root/'done.json')
    for name in ['audit.json','plan.json','arms.npz']:
        assert sha(root/name)==manifest[name]
    rows=read(B/f'{tag}_test.json')
    if dose:rows=[rows[i]for i in read(root/'audit.json')['indices']]
    arms={k:x.astype(float)for k,x in np.load(root/'arms.npz').items()}
    return rows,arms,col(rows,'source'),col(rows,'goal')
def compute(tag):
    rows,z,src,dst=load(tag)
    a={k:info(v,src,dst)for k,v in z.items()}
    q,gap,role,real,g,voc=[col(rows,k)for k in ['query','gap','role','real','group','vocab']]
    p=~real&(src!=dst)
    assert p.sum()==1152 and np.array_equal(p,g<24)
    base=a['000']['win']==src
    m=lambda k:a[k]['margin']
    out={}
    primary={}
    for i,mask in enumerate([p,~real&~p,real&(src!=dst),real&(src==dst)]):
        d={}
        for label,sub in [('all',mask)]+[(f'{j}g{k}',mask&(q==j)&(gap==k))for j in range(3)for k in [0,16]]:
            result={key:basic(v[sub],src[sub],dst[sub]) for key,v in z.items()}
            result['inner_outer']=[int(base[sub&(role==r)].sum())for r in (0,1)]
            result['wordTable']=[[int(base[sub&(voc==w)&(role==r)].sum())for r in (0,1)]for w in (0,1)]
            # Both reciprocal assignments correct, natural control requires both roles.
            step=1 if i>=2 else 2
            other=np.arange(len(rows))^step
            result['paired']=int((base&base[other]&sub).sum()//2)
            result['damage']={k:int((sub&base&(x['win']!=src)).sum())for k,x in a.items()}
            result['KVnonadd']=float((m('110')-m('K')-m('V')+m('100'))[sub].mean())
            result['HRQ']=float((m('111')-m('110')-m('101')-m('011')+m('100')+m('010')+m('001')-m('000'))[sub].mean())
            d[label]=result
        out[['different','same','natural_diff','natural_same'][i]]=d
    def scores(j,k=None):
        return base[p&(q==j)&(True if k is None else gap==k)].astype(float).reshape(24,-1).mean(1)
    primary['exact_syn']=ci(scores(0)-scores(1))
    primary['exact_implicit']=ci(scores(0)-scores(2))
    primary['gapInteraction']=ci(scores(2,16)-scores(2,0)-scores(0,16)+scores(0,0))
    other=np.arange(len(rows))^np.where(real,2,4)
    out['distance']={str(i):dict(flipped=int(((a['000']['win']!=a['000']['win'][other])&p&(q==i)&(gap==0)).sum()),
        net=ci(scores(i,16)-scores(i,0)))for i in range(3)}
    effects=np.stack([m('111')-m(k)for k in ('011','101','110')],axis=1)
    fields={k:col(rows,k)for k in ['group','order','vocab','query','gap','swap','role','real','source','goal','text']}
    fields.update({k:m(k)for k in a})
    fields.update({k:v for k,v in zip('HRQ',effects.T)})
    for k in ['000','111']:
        for entry in ['win','third','penalty','blocked']:fields[k+entry]=a[k][entry]
    forecasts={}
    preds=np.load(B/f'{tag}_pred.npz')
    fields['matchWeight']=preds['p']
    for name,y in preds.items():
        if name=='p':continue
        target=info(y[:,3:14],src,dst)
        err=abs(y[:,:3]-effects)
        for j,path in enumerate('HRQ'):fields[name+path]=y[:,j]
        for key in ['third','win','margin','penalty']:fields[name+key]=target[key]
        forecasts[name]=dict(mae=err[p].mean(0).tolist(),pooled=ci(err[p]),
                pearson=[float(np.corrcoef(u,v)[0,1])if np.ptp(u)>1e-7 else None for u,v in zip(y[p,:3].T,effects[p].T)],
                winner=int((target['win'][p]==dst[p]).sum()),agreement=int((target['win'][p]==a['111']['win'][p]).sum()),
                third=int((target['third'][p]==a['111']['third'][p]).sum()),
                penaltyMAE=float(abs(target['penalty'][p]-a['111']['penalty'][p]).mean()),
                blocked=int(target['blocked'][p].sum()),blockedDetected=int((target['blocked']&a['111']['blocked']&p).sum()),
                marginMAE=float(abs(target['margin'][p]-m('111')[p]).mean()),
                gapError=float(abs((y[other,:3]-y[:,:3])-(effects[other]-effects))[p].mean()),
                originalAgreement=int((y[p,14:].argmax(1)==a['000']['win'][p]).sum()))
    primary['gain']=ci(abs(preds['constant'][p,:3]-effects[p])-abs(preds['match'][p,:3]-effects[p]))
    out['prediction']=forecasts
    out['simple_gate']=all(all(np.array(forecasts['match']['mae'])<forecasts[k]['mae']) and forecasts['match']['third']>forecasts[k]['third'] for k in ['constant','order','mean'])
    out['paths']={str(i):dict(mean=effects[p&(q==i)].mean(0).tolist(),absolute=abs(effects[p&(q==i)]).mean(0).tolist(),
                      positive=(effects[p&(q==i)]>0).sum(0).tolist()) for i in range(3)}
    out['contrasts']=primary
    out['examples']={str(i):dict(prompt=rows[i]['text'],z={k:v[i].tolist() for k,v in z.items()},
       effect=effects[i].tolist(),prediction=preds['match'][i].tolist())for i in (0,2,4,8,16,17,18,19)}
    emit(tag,'paths',fields)
    write(B/f'{tag}_metrics.json',out)
    print(tag,primary,flush=True)
def dose(tag):
    rows,z,src,dst=load(tag,True)
    q=col(rows,'query')
    p=src!=dst
    assert p.sum()==192 and (~p).sum()==64
    a={k:info(v,src,dst)for k,v in z.items()}
    m=lambda k:a[k]['margin']
    fields={k:col(rows,k)for k in ['group','query','swap','role','source','goal','text']}
    fields.update({k:m(k)for k in a})
    fields.update({k+'Win':a[k]['win']for k in a})
    emit(tag,'dose',fields)
    d={}
    for name,sub in [('all',p),('repeat',p&(q==0)),('implicit',p&(q==2)),('same',~p)]:
        d[name]={k:dict(**basic(v[sub],src[sub],dst[sub]),
          damage=int((sub&(a['base']['win']==src)&(a[k]['win']!=src)).sum()))for k,v in z.items()}
    d['contrasts']=dict(mid=ci((m('a0_2')-m('a90_2'))[p]),full=ci((m('a0_4')-m('a60_4'))[p]))
    d['extra']=dict(slope=ci((m('a0_4')-m('a90_4')-m('a0_2')+m('a90_2'))[p]),
        equalProjection=ci((m('a60_4')-m('a0_2'))[p]))
    d['example']={k:v[0].tolist()for k,v in z.items()}
    write(B/f'{tag}_dose.json',d)
    print(tag,d['contrasts'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        compute(tag)
        if (B/(tag[0]+'i')/'done.json').exists():dose(tag)
