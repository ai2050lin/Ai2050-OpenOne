"""P4703: evaluate measured bilateral swap effects with cluster resampling."""
from p4703_panel import *
import json
W=np.vstack([np.ones(N),np.random.default_rng(4703).multinomial(N,np.ones(N)/N,size=4000)])
def total(x):return W@np.asarray(x).reshape(N,-1).sum(axis=1)
def ci(x):
    assert np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def ratio(num,den):
    d=total(den)
    return ci(total(num)/d)if d.min()>0 else None
def dot(a,b):return (a*b).sum(-1)
def sq(a):return dot(a,a)
def winner(a):return np.argmax(a,-1)
def gates(a,rec,picked):
    cal=winner(a['cal']);seen=winner(a['base'][rec])
    left=cal[rec//64*3];right=cal[rec//64*3+2]
    own=np.where(picked,left,right);opp=np.where(picked,right,left)
    ok=own!=opp
    def block(sel):
        t=sel&ok
        return dict(n=int(t.sum()),hit=int((t&(seen==own)).sum()),miss=int((t&(seen==opp)).sum()),
          adv=ratio(t*((seen==own).astype(int)-(seen==opp)),t))
    g={'experiment':block(picked),'ref':block(~picked),'both':block(ok)}
    g['pass']=all(g[k]['adv']is not None and g[k]['adv'][1]>0 for k in ('experiment','ref'))
    return g
def study(B,idx):
    x=B['baseReplay'][idx];t=B['target'][idx]
    d=t-x
    y={k:v[idx]-x for k,v in B.items()}
    den=total(sq(d))
    y['sum']=y['direct']+y['indirect']
    y['sumKV']=y['key']+y['value']
    points={k:1-total(sq(d-v))/den for k,v in y.items()}
    result={}
    sw=(winner(x)!=winner(t))
    for k,v in y.items():
        result[k]=dict(R=ci(points[k]),p=ci(total(dot(v,d))/den),energy=ci(total(sq(v))/den),
            rmse=float(np.sqrt(sq(v-d).mean()/11)),hit=int(((winner(v+x)==winner(t))&sw).sum()),
            false=int(((winner(v+x)!=winner(t))&~sw).sum()))
    def diff(a,b):return ci(points[a]-points[b])
    test=dict(addI=diff('joint','direct'),addD=diff('joint','indirect'),
        right=diff('joint','wrongJoint'),jointVsSum=diff('joint','sum'),
        IvsWrong=diff('indirect','wrong'),Kv=diff('value','key'),
        early=diff('indirect','late8'),mid=diff('late8','late14'),
        vsNatural=diff('joint','naturalPair'),
        interaction=ci(total(sq(y['joint']-y['sum']))/den),
        IvsNatural=ci(1-total(sq(y['indirect']-y['naturalSix']))/total(sq(y['naturalSix']))),
        kvInter=ci(total(sq(y['indirect']-y['sumKV']))/total(sq(y['indirect']))))
    verdict={'I':test['addI'][1]>0 and test['right'][1]>0,'D':test['addD'][1]>0,
      'joint':result['joint']['R'][0]>=.8 and result['joint']['R'][1]>0}
    return dict(n=len(idx),switch=int(sw.sum()),effect=result,test=test,verdict=verdict)
def trace(root,j):
    data=dict(np.load(root/'trace.npz'));r={}
    def report(v):
        e,h,c,b=v.T
        out= j^1
        def calc(ind):
            return dict(power=ratio(e[ind],h[ind]),projection=ratio(c[ind],h[ind]),
                recovery=ratio(2*c[ind]-e[ind],h[ind]))
        return dict(on=calc(j),off=calc(out),ratio=ratio(e[out],e[j]),
            cos=ratio(b[j],np.sqrt(e[j]*e[out])))
    for path in ('from0','kOnly','vOnly','from8','from14'):
        v={int(k.split('_')[0]):z.astype(float) for k,z in data.items()if k.endswith('_'+path)}
        r[path]={'blocks':{str(k):report(z)for k,z in v.items() if k>min(v)},'read':report(sum(z for k,z in v.items()if k>=14))}
    return r
def suppress(B,j):
    # keep the donor V perturbation constant at each layer while switching its receiver.
    v={k:sq(z-B['baseReplay'])for k,z in B.items()}
    out=j^1
    def comp(a,b):return ratio(a,b)
    r={k:comp(val[out],val[j])for k,val in v.items() if k!='baseReplay'}
    r['fixedOn']=comp(v['opposite'][out],v['indirect'][j])
    r['fixedOff']=comp(v['indirect'][out],v['opposite'][j])
    r['offDirOn']=comp(v['otherCueNorm'][j],v['indirect'][j])
    r['onDirOff']=comp(v['otherCueNorm'][out],v['indirect'][out])
    r['both']=all(r[k][2]<1 for k in ('fixedOn','fixedOff'))
    return r
def evaluate(tag):
    root=R/tag[0]
    for name,digest in read(root/'done.json').items():assert sha(root/name)==digest
    a=dict(np.load(root/'arms.npz'))
    rows=read(R/f'{tag}.json')['rows']
    order=np.arange(1024)
    on=np.array([row['chosen']for row in rows[::2]])
    j=order[on];assert (on[j^1]==False).all()
    oldbase=dict(np.load(prev02/tag[0]/'arms.npz'))
    B={k:center(z.astype(float)) for k,z in a.items() if k!='base'}
    B['target']=center(a['base'][1::2].astype(float))
    gateset={};stats={}
    for name,mask in [('all',order>=0),('space',order%32<16),('size',order%32>=16)]+[(str(k),order//4%8==k)for k in range(8)]:
        g=gates(oldbase,order[mask]*2+2048,on[mask])
        gateset[name]=g
        sel=order[mask&on]
        stats[name]={'on':study(B,sel),'off':study(B,sel^1),'suppress':suppress(B,sel)}
    tr=trace(root,j)
    write(R/f'{tag}_stats.json',stats);write(R/f'{tag}_trace.json',tr)
    write(R/f'{tag}_gates.json',gateset)
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8') as f:
        for i,row in enumerate(rows[::2]):
            choice={k:colors[v[i].argmax()] for k,v in B.items()}
            f.write(json.dumps(dict(row=i,model=tag,oldRow=2048+2*i,prompt=row['text'],donor=rows[2*i+1]['text'],on=bool(on[i]),choice=choice))+'\n')
    print(tag,'gates',[(k,v['pass'])for k,v in gateset.items()])
    for key in ('on','off'):
        st=stats['all'][key];print(key,st['switch'],st['verdict'])
        print('R: D I joint naturalPair wrongJoint K V B8 B14 sum',np.round([st['effect'][k]['R'][0] for k in ('direct','indirect','joint','naturalPair','wrongJoint','key','value','late8','late14','sum')],4))
        for k in ('addI','addD','right','IvsNatural','early','mid'):print(k,np.round(st['test'][k],4))
    print('trace',tr['from0']['read'])
    for k in ('fixedOn','fixedOff','indirect','direct','joint','target'):
        print(k,np.round(stats['all']['suppress'][k],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
