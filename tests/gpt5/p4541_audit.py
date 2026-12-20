"""P4541 independent file-chain, recovery, paired-design and numeric audit on same host."""
from p4541_base import *
OK=['law','bridge_fixed','split','source','paired','trace_fixed','calibration','factor','interaction','early','impact_fixed','windows','epochs']
BAD=['bridge','route','trace','impact']
def audit():
    print(now(),'checking',flush=True)
    prior=origin()
    code={f.name:sha(f)for f in sorted(HERE.glob('p4541_*.py'))}
    ix={};failed={};timings={}
    for k in OK:
        ix[k]=stage(k)
        p=read(DIR/k/'offline_plan.json')
        require(all(ix[n]==h for n,h in p['dependencies'].items()),'ordering '+k)
        require(p['snapshot']==read(R/'eval/offline_plan.json')['snapshot'],'snapshot')
        runtime=DIR/k/'local/runtime.json'
        if runtime.exists():
            rt=read(runtime);require(rt['receipt'] is None and rt['offline'] and rt['plan']==sha(runtime.parents[1]/'offline_plan.json'),'offline')
            lines=(runtime.parent/'output.log').read_text(encoding='utf8').splitlines()
            require('done 41/41' in lines[-1],'progress')
            timings[k]=[lines[0],lines[-1]]
    for k in BAD:
        d=DIR/k/'local';rec=read(d/'index.json')
        require(rec['state']=='failed' and rec['plan']==sha(d.parent/'offline_plan.json') and rec['files']==files(d),'failure '+k)
        failed[k]=dict(index=sha(d/'index.json'),cause=rec['error'].splitlines()[-1])
    print(now(),'arrays',flush=True)
    # Recompute paired differences by a separate path. F,H,A,B are columns 0,1,2,3 as stored in P4540.
    X=fields('eval');m=X['meta'];v=X['L'][:,:4,:11];S=m['primary']
    err=v[:,1]+v[:,0]-v[:,2]-v[:,3]
    d=v[:,1]-v[:,0];R1=1-np.var(err[S],axis=1).sum()/np.var(d[S],axis=1).sum()
    def c(n,f):
        with (DIR/n/'local'/(f+'.csv')).open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
    require(abs(R1-float(c('law','factor')[0]['addR']))<1e-10,'independent add')
    ready=np.load(DIR/'bridge_fixed/local/bridge.npz')
    require(np.array_equal(ready['native'][:,:4,:11],v),'baseline exact')
    src=np.load(DIR/'source/local/patch.npz');ids=src['idx']
    a=np.load(DIR/'early/local/partial.npz');w=np.load(DIR/'windows/local/window.npz')
    link=a['raw'];require(np.array_equal(ids[link],a['ix'])and np.array_equal(w['ix'],a['ix']),'ancestry')
    proc=[np.load(DIR/k/'local/h40.npy',mmap_mode='r')for k in ('source','early','windows')]
    require(np.array_equal(proc[0][link,7],proc[1][:,7])and np.array_equal(proc[1][:,2],proc[2][:,7]),'causal replay')
    # Different implementation: equal weight to genus, paired scores centered with a projector, no nonlinear classifier.
    P=np.eye(11)-np.ones((11,11))/11
    def estimate(L,idx,b,g,k):
        diff=(L[b,k,:11].astype(float)-L[b,0,:11])@P;want=(L[b,g,:11].astype(float)-L[b,0,:11])@P
        _,inv,counts=np.unique(m['genus'][idx[b]],return_inverse=True,return_counts=True)
        weights=1/counts[inv]
        return float(1-(weights@sq(want-diff))/(weights@sq(want)))
    require(len(link)==3000 and np.array_equal(link[-4:],link[:4]),'right padding')
    link=link[:-4]
    b=np.flatnonzero((link<413*8)&(link%8>=4)&(link%4<2))
    require(len(b)==764,'matched subset')
    values={}
    for stageName,n,k,table,field,tgt,mask in [('early',a,2,'impact_fixed','effects',7,'hs12'),('window',w,1,'epochs','windows',7,'1'),('window4',w,4,'epochs','windows',7,'4')]:
        rr=estimate(n['native'],a['ix'],b,tgt,k)
        other=[v for v in c(table,field)if v['mode']=='native'and v['reg']=='1'and v['order']=='0'and v['pool']=='primary'and v.get('mask',v.get('arm'))==mask]
        require(len(other)==1 and abs(rr-float(other[0]['R']))<1e-10,'recalc')
        values[stageName]=rr
    out=dict(phase=4541,parent=PRE,receipt=None,offline=True,success=ix,failed=failed,code=code,runtime=timings,alternative=values,
           primary=float(R1),limitation='Same host, existing flower prompts. Not independently replicated. No edit, new lockbox or natural answer claim.')
    path=DIR/'audit.json'
    if path.exists():require(read(path)==out,'audit drift')
    else:save(path,out)
    items=[q for q in DIR.rglob('*')if q.is_file()]
    print(now(),sha(path),len(items),sum(p.stat().st_size for p in items),values,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
