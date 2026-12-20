"""P4496 same-node verification of plans and raw arrays with separate formulas."""
from p4496_base import *
import p4496_energy as en,p4496_finite as stopped,p4496_finite2 as ft,p4496_switch as sw
import p4473_verify as audit,p4496_product as pr,p4496_risk as ri
def eq(a,b0):
    need(np.allclose(a,b0,atol=1e-7,rtol=2e-6),'reduction '+str((a,b0))[:220])
def score0(a,p):
    return 1.-np.sum((a-p)**2)/np.sum(a*a)
def difference(a):
    return np.hstack([a[::8]+a[6::8]-a[2::8]-a[4::8],a[1::8]+a[7::8]-a[3::8]-a[5::8]])
def color(z):
    a=z[...,[0,1,2,3,4,5,6,7,8,10]].astype(float)
    return a-a.mean(-1,keepdims=True)
def readout(p):
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    return color((J@p[:,:,None])[...,0])
def panels():
    for i,fr in enumerate(FRAMES):
        for name,fn in [('single',lambda a:a),('interaction',difference)]:
            yield fr,name,lambda a:fn(a[680*i:680*(i+1)])
def raw():
    v=np.concatenate([np.load(pp.D/f'd{l}.npy') for l in [28,30]],axis=-1).astype(float)
    x={'V':v}
    with np.load(pp.D/'precision.npz') as z:
        for k in ['native','score32','tail32']:
            c=color(np.load(pp.D/'scores.npy') if k=='native' else z[k])
            x[k]=c[:,2:]-c[:,1:2]
    return x
def energy(y):
    v=np.load(pp.D/'energy.npy').astype(float)
    t=np.load(st.D/'energy.npy')[:,:,0].astype(float)
    r=np.load(en.D/'bound.npy')
    count=0;rep=read(en.D/'conclusion.json')
    for j,k in enumerate([13,14,15,16,17,18,0,19]):
        a=ds.BR[j];rr=rep[str(a)]
        for i,fr in enumerate(FRAMES):
            sl=slice(340*i,340*(i+1))
            actual=np.sqrt(v[:,k,sl])
            b0=np.linalg.norm(actual-abs(a)*np.sqrt(t[:,sl]),axis=1)/np.linalg.norm(actual,axis=1)
            eq(b0,r[j,i]);count+=25
            sl=slice(680*i,680*(i+1))
            target=y['V'][sl,k].reshape(680,2,-1)
            d=np.load(st.D/'trace.npy')[sl,0].astype(float).reshape(680,2,-1)
            unit=d/np.linalg.norm(d,axis=-1,keepdims=True)
            eq(np.sum((target*unit).sum(2)**2)/np.sum(target**2),rr['perHead'][fr]['single']['R'][0])
            count+=1
    return count
def finite(y):
    z=np.load(ft.D/'estimate.npy').astype(float)
    rep=read(ft.D/'conclusion.json')
    n=0
    e=np.load(ft.D/'energy.npy')
    for j,a in enumerate(ft.ARMS):
        bad=not (np.isfinite(e[:,:,j]).all() and np.isfinite(z[:,j]).all())
        need(bad==(a['key'] in rep['invalid']),'validity')
        if bad:continue
        k=ds.ORDER[ds.BR.index(a['dose'])]
        h=readout(z[:,j])
        for m,v in y.items():
            for fr,name,fn in panels():
                eq(score0(fn(v[:,k]),fn(z[:,j] if m=='V' else h)),rep[a['key']][m][fr][name]['R'][0])
                n+=1
    return n
def switches(y):
    scores=np.load(pp.D/'scores.npy')[:,:,:11].astype(float)
    x=np.load(ft.D/'estimate.npy').astype(float)
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    rep=read(sw.D/'conclusion.json')
    b0=scores[:,1];target=scores[:,2].argmax(1)
    original=b0.argmax(1);tab=lines(sw.D)
    n=0
    for k in ft.KEYS[:14]:
        if k in read(ft.D/'source.json')['invalid']:continue
        pred=(b0+(J@x[:,ft.idx(k),:,None])[...,0]).argmax(1)
        need(all(row[k]==b.HUES[v] for row,v in zip(tab,pred)),'switch')
        for i,fr in enumerate(FRAMES):
            sl=slice(680*i,680*(i+1))
            a=rep[fr];eq(int((pred[sl]==target[sl]).sum()),a['exact'][k])
            def pairs(v):return (v[sl]!=original[sl]).reshape(-1,2,4).all(1)
            p,q=pairs(pred),pairs(target)
            eq(int(p.sum()),a['pair'][k]['called']);eq(int(q.sum()),a['pair'][k]['positive'])
            eq(int((p&q).sum()),a['pair'][k]['hits']);n+=4
    return n
def restore(mod):
    result=audit.stage(mod)
    _,q,s=mod.design()
    need(s==read(mod.D/'selection.json'),'selection')
    rep,tab,summary=mod.score(q,s,False)
    need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+mod.ROOT.name)
    src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
    need(result['bytes']<=72*2**20,'disk')
    if (mod.D/'runtime.json').exists():
        runtime=read(mod.D/'runtime.json')
        need(runtime['plan']==file_sha(mod.ROOT/'plan.json') and runtime['receipt']==result['receipt'],'runtime')
    return result
def products(y):
    r=read(pr.D/'conclusion.json');z=np.load(pr.D/'estimate.npy').astype(float)
    n=0
    def part(a,k):
        i,j,l={'att_mlp':(5,6,8),'gate_up':(4,3,5),'weight_value':(2,1,6),'at13':(9,11,8),'at20':(10,12,8)}[k]
        return a[:,0]+a[:,l]-a[:,i]-a[:,j]
    def diff(m,k):
        if k in pr.CUT:return y[m][:,pp.BR.index(k)]-y[m][:,0],z[:,pr.idx(k)]-z[:,pr.idx('quadratic')]
        if k.startswith('I_'):
            p=z[:,[pr.idx('quadratic')]+[pr.idx(x) if x!='spin' else 0 for x in pp.BR[1:13]]]
            return part(y[m],k[2:]),part(p,k[2:])
        return y[m][:,0],z[:,pr.idx(k)]
    for m in ('V','native'):
        for k,rr in r[m].items():
            a,g=diff(m,k)
            if m!='V':g=readout(g)
            for fr,name,fn in panels():
                eq(score0(fn(a),fn(g)),rr[fr][name]['R'][0]);n+=1
    return n
def risk(q):
    rep=read(ri.D/'conclusion.json')
    ids=np.arange(N).reshape(2,85,8)
    table=lines(ri.D)
    rows=crosscheck(q);colors=q['design']['colors']
    new=np.array([colors.index(r['actual']) for r in table])
    b0=np.array([colors.index(r['before']) for r in table])
    gold=np.array([r['gold'] if r['gold'] is not None else -1 for r in rows])
    old=lines(sw.D);count=0
    active=np.array([row['case_id']==r['case'] and r['actual']==prev['actual'] for r,row,prev in zip(table,rows,old)])
    need(active.all() and len(table)==N,'case identity')
    for i,fr in enumerate(FRAMES):
        a=ids[i]
        one=a[:,:2];two=one+2
        ok=(b0[one]==gold[one])&(b0[two]==gold[two])
        eq(int(ok.sum()),rep[fr]['eligible'])
        def lone(z):
            c=(z!=b0)
            return ok&(c[one]^c[two])&~c[one+4]&~c[two+4]
        target=lone(new)
        for k,row in rep[fr]['isolated'].items():
            p=np.array([colors.index(r[k]) for r in table]);pred=lone(p)
            eq([target.sum(),pred.sum(),(target&pred).sum()],[row['positive'],row['called'],row['hits']])
            count+=3
    stable=0;hits=[0,0]
    for j in range(85):
        a=ids[:,j]
        if (gold[a[:,:4]]!=b0[a[:,:4]]).any():continue
        stable+=1
        for pos in (0,1):
            u=a[:,pos*2:pos*2+2]
            if (new[u]!=b0[u]).all() and len(set(new[u].ravel()))==1 and (new[a]!=b0[a]).sum()==4:hits[pos]+=1
    eq(rep['persistent']['actual'],hits);eq(rep['persistent']['baseline'],stable)
    return count+3
def main():
    disk(BASE);ft.prior()
    import p4494_verify as av
    stages=dict(finite=av.bad(stopped,ft.BAD,'finite V'))
    for mod in [en,ft,sw,pr,ri]:
        stages[mod.ROOT.name]=restore(mod)
    for p,q in [(en,stopped),(en,ft),(ft,pr),(ft,sw)]:
        a,b1=stages[p.ROOT.name],stages[q.ROOT.name]
        need(a['index']==q.PAR and a['end']<=b1['start'],'parent')
    need(stages['finite']['end']<=stages['finite2']['start'],'ordering')
    need(ri.PAR==stages['product']['index'] and ri.OTHER==stages['switch']['index'] and
        stages['product']['end']<=stages['risk']['start'],'risk')
    with threadpool_limits(limits=2):
        y=raw()
        counts=dict(energy=energy(y),finite2=finite(y),switch=switches(y),product=products(y),risk=risk(en.design()[1]))
    out=dict(stages=stages,counts=counts,previous=REF96,script=file_sha(HERE/'p4496_verify.py'),
          bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload',
          failed_steps=dict(finite='nonfinite tensor, use finite2 with rule-level exclusions'))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
