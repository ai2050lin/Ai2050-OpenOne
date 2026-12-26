"""Four-cell response analysis. Objects in a common block are never resampled independently."""
from p4654_predict import *
import csv
def dump(name,rows):
    with (B/name).open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def load(tg):
    check_write(B,100<<20)
    q=read(O53/'qualification.json');ds=q['dirs'];idx=xyz(q)
    p=B/read(B/'inputs.json')[tg]
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    assert read(p/'phase.json')['pred']==sha(B/'pred.json')
    for k,h in read(B/'pred.json').items():assert sha(ROOT/k)==h
    z=np.load(p/'result.npz')
    old=np.load(O53/(tg[0]+'1/y.npy'))[:-2].reshape(-1,3,2,11).astype('d')
    new=z['base'][:-2].reshape(-1,3,2,11).astype('d')
    y=join(old,new)
    strict=np.array([d['strict'] for d in ds])
    blocks=np.array([d['block']for d in ds])
    return q,idx,y,z,strict,blocks
def join(old,new):return np.concatenate([old,new],-2)[...,[0,2,3,1],:]
def axes(v):
    a,b,c,d=v.T
    return dict(prefix=(c+d-a-b)/2,tail=(b+d-a-c)/2,mixed=d-b-c+a)
def blue(y):return -gap(y).max(-1)
def f(y):return -np.logaddexp.reduce(gap(y),axis=-1)
def audit(tg):
    q,idx,y,z,st,blocks=load(tg)
    h=O53/(tg[0]+'3');cal=np.load(h/'cal.npz')
    n=len(idx);j=np.arange(n)
    raw=np.load(h/'effects.npz')['y'].astype(float)
    old=raw[cal['pick'],j].reshape(n,3,3,2,11)
    edit=join(old,z['edited'])
    base=y[idx]
    w=edit.argmax(-1);before=base.argmax(-1)
    gold=np.array([d['gold']for d in q['dirs']])
    eligible=(before==gold[:,None,None,None]).all((1,2,3))&st
    ids=np.array([v['gold']for v in q['items']])
    ok=y.argmax(-1)==ids[:,None,None]
    ci=lambda x:bootstrap(np.asarray(x,float),blocks)
    out=dict(eligible=np.where(eligible)[0].tolist(),all12=int(ok.all((1,2)).sum()),natural=ok.sum(0).tolist(),neutral=z['base'][-2:].argmax(-1).tolist())
    def compare(x):
        a=axes(x)
        return dict(mean=[ci(i)for i in x.T],signed={k:ci(v)for k,v in a.items()},absolute={k:ci(abs(v))for k,v in a.items()},tailAdv=ci(abs(a['tail'])-abs(a['prefix'])))
    out['contrast']={k:compare(v)for k,v in dict(before=blue(base[:,0,0]),after=blue(edit[:,0,0]),gain=blue(edit[:,0,0])-blue(base[:,0,0]),fgain=f(edit[:,0,0])-f(base[:,0,0])).items()}
    hit=(w==1);teach=hit[:,0,0,0]
    safe=(w[:,1:]==before[:,1:]).all((1,2,3))
    eng=hit[:,0,0].all(-1);all12=hit[:,0].all((1,2))
    for label,m in dict(all=np.ones(n,bool),strict=st,eligible=eligible,taught=st&teach).items():
        a=m&all12&safe
        out[label]=dict(n=int(m.sum()),hit=hit[m,0,0].sum(0).tolist(),sameName=int((m&eng).sum()),enSafe=int((m&eng&safe).sum()),
             safe=int((m&safe).sum()),all12=int((m&all12).sum()),exact=int(a.sum()),pairs=int((a&a[j^1]).sum()//2))
    curves=np.load(B/(tg+'_forecast.npz'))['curves']
    actual=z['dose'].astype('d')
    def first(v):
        w=v.argmax(-1);b=w!=y[idx[:,0],0,1:3].argmax(-1)[None]
        ix=b.argmax(0)
        return np.where(b.any(0),ix,-1),np.where(b.any(0),np.take_along_axis(w,ix[None],0)[0],-1)
    t,l=first(actual);out['cross']=dict(active=int((t>=0).sum()),third=int(((l!=-1)&(l!=1)).sum()))
    for name,pr in zip(['prefix','tail','mix'],curves):
        u,v=first(pr);b=u==t
        out['cross'][name]=dict(same=int((b&(l==v)).sum()),when=int(b.sum()),mae=ci(abs(blue(actual)-blue(pr)).mean((0,2))),activeSame=int((b&(l==v)&(t>=0)).sum()))
    rows=[]
    for i,d in enumerate(q['dirs']):
        for slot,k in enumerate(idx[i]):
            obj=q['items'][k]
            for lang,name in enumerate(obj['names']):
                for a in range(4):
                    key=(i,slot,lang,a)
                    rows.append(dict(direction=i,block=d['block'],target=q['items'][idx[i,0]]['names'][0],role='ABC'[slot],name=name,frame=['00','01','10','11'][a],
                        strict=int(st[i]),eligible=int(eligible[i]),dose=cal['doses'][cal['pick'][i]],original=colors[before[key]],winner=colors[w[key]],start=blue(base[key]),end=blue(edit[key]),gain=blue(edit[key])-blue(base[key])))
    dump(tg+'_cells.csv',rows)
    write(B/(tg+'_audit.json'),out)
    print(tg,out['strict'],out['taught'],out['eligible'],out['contrast']['gain'],out['cross'])
if __name__=='__main__':
    for t in tags:audit(t)
