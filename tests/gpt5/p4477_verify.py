"""Read-only replay and independent checks for P4477, no model calls. Only write new manifest."""
import csv
import p4473_verify as audit,p4476_verify as previous,p4477_causal as c,p4477_protect as pr
from p4477_protect import two,a,p,n,r,BASE,need,read,save,check_write,file_sha,src,parent,HERE,lines,b,np,threadpool_limits,f64
from tokenizers import Tokenizer
def source():
    hist=read(n.nat.D/'questions.json')['cases'];raw=read(n.D/'questions.json')['cases']
    need(n.build()['cases']==raw and r.reserve()==read(r.D/'reserve.json'),'frozen')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    inv=n.nat.m
    pool={v['taxon']:v for v in read(inv.D/'pool.json')}
    refs={v['taxon']:pool[v['taxon']] for v in raw}
    families={v['family'] for v in hist}
    for tag,path in [('NHM',inv.nh.F),('KO',inv.p.F),('USDA',inv.mat.USDA)]:
        ix={v['usda'] if tag=='USDA' else v['raw'][tag][0]:v for v in refs.values() if tag=='USDA' or tag in v['raw']}
        with path.open(encoding='cp1252' if tag=='USDA' else 'utf-8-sig',errors='replace',newline='') as f:
            for j,x in enumerate(csv.DictReader(f),2):
                if j not in ix:continue
                v=ix.pop(j)
                if tag=='USDA':
                    need(x['Common Name']==v['common'] and x['Symbol']==v['code'] and not x['Synonym Symbol'] and
                         x['Scientific Name with Author'].split()[:2]==v['taxon'].split(),'usda')
                elif tag=='NHM':
                    need(x['taxon'].strip()==v['taxon'] and v['raw'][tag][1:]==[x['wfo'],x['flower colour'],x['fruit colour']],'nhm')
                else:
                    need(x['standard_taxon_name_binominal'].strip()==v['taxon'] and v['raw'][tag][1:]==[x[k] for k in
                        ['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']],'ko')
        need(not ix,'missing lines')
    nc={v['taxon']:v for v in read(inv.nc.D/'roster.json')}
    for i,v in enumerate(raw):
        w=refs[v['taxon']]
        need(w['new'] and not w['seen'] and w[v['name']]==v['noun'] and v['newfamily']==(v['family'] not in families),'lookup')
        need(v['sources']==w['flower_sources'] and set(v['sources'].values())=={n.HUES[v['gold']]},'sources')
        if 'NCSU' in v['sources']:need(nc[v['taxon']]['flower']==[n.HUES[v['gold']]],'nc')
        need(tok.encode(v['text'],add_special_tokens=False).ids==v['ids'] and max(v['spans']['N']+v['spans']['P'])<v['pos'][-1],'tokens')
        t=raw[i^6]
        need(t['taxon']==v['taxon'] and t['name']!=v['name'] and t['order']!=v['order'] and raw[i^1]['taxon']!=v['taxon'],'pair')
    for key in [lambda v:v['genus'],lambda v:v['noun'].lower(),lambda v:v['taxon'].split()[1][:5]]:
        need(not set(map(key,hist))&set(map(key,raw)),'historical overlap')
    return dict(species=len(refs),n=len(raw),genera=len({v['genus'] for v in raw}))
def gallery():
    ids=np.arange(1360).reshape(-1,4,2).transpose(1,0,2).reshape(4,340)
    x=audit.bits(np.load(n.D/'main_hs32.npy',mmap_mode='r')[:,3]).astype(float)
    hs=audit.bits(np.load(c.D/'last32.npy',mmap_mode='r')).astype(float)
    obs=np.load(c.D/'lookup.npy',mmap_mode='r')
    def unit(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
    def whitening(k):
        mu=x[k].mean(0);u=unit(x[k]-mu)
        lam,W=np.linalg.eigh(u@u.T)
        V=(W.T@u)/np.sqrt(np.maximum(lam[:,None],1e-15))
        a=lam>1.e-8
        def apply(z):
            f=unit(z-mu)
            return unit(2*f+((f@V[a].T)*(1/np.sqrt(lam[a]+.25)-2))@V[a])
        return apply
    maps=[whitening(k) for k in ids]
    err=0
    for i,k in enumerate(ids):
        w=maps[i^3](x[ids[i^3]])
        cos=maps[i](x[k])@w.T
        density=np.sort(cos,0)[-10:].mean(0)
        for j in range(hs.shape[1]):
            y=maps[i](hs[k,j])@w.T
            score=2*y-density-np.sort(y,1)[:,-10:].mean(1)[:,None]
            err=max(err,float(np.max(abs(obs[k,j]-score))))
    need(err<1.e-8,'gallery')
    return dict(comparisons=int(obs.size),max_abs=err)
def intervention():
    q=p.data();pred=audit.decisions(np.load(c.D/'scores.npy'),q)
    z=audit.bits(np.load(c.D/'block34.npz')['z'])
    keys=lines(c.D);strict=np.array([v['strict'] for v in keys]);lock=np.load(p.D/'locked.npz')
    need(np.array_equal(pred,[v['answers'] for v in keys]) and np.array_equal(z,[v['z'] for v in keys]),'answers')
    test=np.load(c.D/'lookup.npy');winner=test.argmax(-1)
    need(((test==test.max(-1,keepdims=True)).sum(-1)==1).all(),'ambiguity')
    truth=np.array([2*(i//8)+i%2 for i in range(len(keys))])
    failed=(winner[:,0]==truth)&(winner[:,4]!=truth)
    need(np.array_equal(failed,[v['failure'] for v in keys]),'errors')
    current=np.argsort(lock['natural'],axis=1)[:,-2]
    danger=lock['direct'].copy();danger[np.arange(len(keys)),winner[:,0]]=-np.inf
    counts=[int((failed&(x==winner[:,4])).sum()) for x in [current,danger.argmax(1)]]
    need(counts==[58,78],'specific missed ids')
    need(np.array_equal(test[:,4],test[:,5]) and np.array_equal(z[:,5],z[:,0]),'chronology')
    lost=strict&(pred[:,4]!=pred[:,0]);rescued=lost&(pred[:,5]==pred[:,0])
    need([lost.sum(),rescued.sum()]==[81,33],'rescue')
    # Re-fit from the prior interventions only, by SVD instead of normal equations.
    old=p.train
    eligible=[j for j,x in enumerate(r.fc.data()['cases']) if x['panel']!='organ']
    t=np.array(eligible)
    obs=np.load(old.D/'scores.npy')[:,:,:11].astype(float);y=obs[t,old.ARMS.index('H')]-obs[t,0]
    a=audit.bits(np.load(old.D/'block34.npz')['z']).astype(float)
    y=np.column_stack((y-y.mean(1,keepdims=True),a[t,old.ARMS.index('H')]-a[t,0]))
    d=[];fresh=[]
    for tag,l in [('A',28),('B',30)]:
        h=audit.bits(np.load(n.nat.D/f'main_{l}.npz')['head'][:,:128]).astype(float)
        w=h[t^1]-h[t];scale=np.linalg.norm(w)/np.sqrt(len(t));d.append(w/scale)
        v=audit.bits(np.load(n.D/f'main_{l}.npz')['head']).astype(float)
        for k in range(4):
            ix=np.flatnonzero((np.arange(len(v))//2)%4==k)
            need(np.array_equal(lock[tag][ix],np.broadcast_to(p.bits(v[ix].mean(0)),(len(ix),256))),'mean')
        fresh.append((audit.bits(lock[tag][:,:128])-v[:,:128])/scale)
    X=np.hstack(d)/np.sqrt(2);Y=np.hstack(fresh)/np.sqrt(2)
    left,s,right=np.linalg.svd(X,full_matrices=False)
    alt=((Y@right.T)*(s/(s*s+.25)))@(left.T@y)
    need(abs(alt-lock['prediction']).max()<1.e-7,'old ridge')
    return dict(arms=len(c.ARMS),decisions=int(pred.size),lost=int(lost.sum()),rescued=int(rescued.sum()),winner_counts=counts,
        predictions=int(alt.size),fit_max=float(abs(alt-lock['prediction']).max()))
def keys():
    z=np.load(n.D/'main_address.npz')
    def matrix(field):
        h=audit.bits(z[field]).astype(float);return h.reshape(-1,4,2,h.size//1360).transpose(1,0,2,3).reshape(4,340,-1)
    gate=matrix('gate');u=matrix('x')*gate/(1+np.exp(-gate))
    raw=np.load(a.D/'transfer.npz')
    e=0;tested=0
    def dual(x):
        Q,R=np.linalg.qr(x.T,mode='reduced')
        return np.linalg.solve(R,Q.T)
    # X.T=QR => X=R.T Q.T, dual=inv(R) Q.T.
    for delta,key in [(1,'dual_order'),(2,'dual_name'),(3,'dual_both')]:
        saved=raw[key]
        for j in range(4):
            value=dual(u[j])@u[j^delta].T
            e=max(e,float(abs(value-saved[j]).max()));tested+=value.size
    controls=read(two.D/'fit.json')['selectors'];pil=np.load(n.D/'pilot_address.npz')
    g=audit.bits(pil['gate']).astype(float);w=audit.bits(pil['x']).astype(float)*(g/(1+np.exp(-g)))[:,None]
    pts=w.reshape(-1,4,2,w.shape[-1]);shift=(pts[:,::2]-pts[:,1::2]).reshape(-1,w.shape[-1])
    for extra,kind in [(shift[:0],'base'),(shift,'shift')]:
        ref=np.load(pr.D/'conditions.npz')
        both=ref['twoNames_'+kind];auto=ref['auto_'+kind]
        for i in range(2):
            duals=dual(np.vstack([u[i],u[i+2],extra]))
            for j in [i,i+2]:
                d=0 if j==i else 340
                for target,assignment in [(both,np.arange(340)),(auto,np.array(controls[j]))]:
                    k=duals[d:d+340]+duals[340-d+assignment]
                    for pos,other in enumerate([j^3,j^1]):
                        value=k@u[other].T;e=max(e,float(abs(value-target[j,pos]).max()));tested+=value.size
    need(e<1.e-6,'qr transfer')
    return dict(checked=tested,max_abs=e)
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    stages={};last=None
    for mod in [r,n,p,c,a,two,pr]:
        t=audit.stage(mod);stages[mod.ROOT.name]=t
        need(not last or last<t['start'],'order');last=t['end']
        _,q,s=mod.design()
        report,tab,stats=mod.score(q,s,False)
        need(report==read(mod.D/'conclusion.json') and tab==lines(mod.D),'summary '+mod.ROOT.name)
        if stats:src.write_csv(mod.D/'pairs.csv',stats)
    original=previous.nat;previous.nat=n
    try:dec=previous.decisions()
    finally:previous.nat=original
    report=dict(previous=r.REF,code=file_sha(HERE/'p4477_verify.py'),local_only=True,stages=stages,source=source(),decisions=dec,
        gallery=gallery(),intervention=intervention(),keys=keys(),bytes=sum(t['bytes'] for t in stages.values()))
    path=BASE/'verification.json'
    if not path.exists():save(path,report)
    need(report==read(path),'manifest')
    print('verified',file_sha(path))
if __name__=='__main__':main()
