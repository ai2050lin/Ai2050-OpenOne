"""P4518. Local manifest and separate checks against source states. No center."""
from p4518_controls import *
from p4518_contrast import C18
def audit18():
    q=prior18();path=BASE18/'audit.json'
    roots=[S18,F18,N18,C18,I18,R18,K18]
    stages={r.name:check18(r)for r in roots}
    for r in roots:
        spec=read(r/'offline_plan.json')
        need(spec['snapshot']==q['snapshot'] and all(stages[k]==v for k,v in spec['inputs'].items()),r.name)
    orig=BASE18/'route';old=read(orig/'local/index.json')
    need(old['state']=='failed'and "keyword argument 'plane'"in old['error'] and old['files']==src.inventory(orig/'local'),'failed')
    need(file_sha(orig/'offline_plan.json')==old['plan']and all(file_sha(HERE/k)==h for k,h in read(orig/'offline_plan.json')['code'].items()),'prior stage')
    first=(HERE/'p4518_route.py').read_text('utf-8')
    need(first.replace("BASE18/'route'","BASE18/'route_fixed'").replace('archive18(R18,plane=Q','archive18(R18,basisQ=Q')==(HERE/'p4518_route_fixed.py').read_text('utf-8'),'only path and npz name changed')
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    need(not ({m['a'][u]['family']for u in te}&{m['a'][u]['family']for u in tr}),'family')
    need(p==prompts17(m),'address')
    H=act18(29)[0][:,[14,10]].reshape(len(p),-1).astype(float)
    s=np.load(S18/'local/panel.npz');r=np.load(R18/'local/panel.npz')
    need(abs(H@r['effective']-s['headsAll'][:,[54,50],:2].sum(1)).max()<1e-8,'write')
    n=np.load(N18/'local/panel.npz');ij=n['ij']
    X=H[h];B=r['basisQ']
    fit=[];res=n['responses'][NAMES18.index('heads'),0]
    # Re-evaluate using pairwise costs (rather than sign of a dot product).
    for tag,v in [('heads',X),('plane',X@B),('null',X-X@B@B.T)]:
        a,c=ij.T
        true=(v[a,0]-v[a,1,::-1])**2+(v[c,0]-v[c,1,::-1])**2
        swapped=(v[a,0]-v[c,1,::-1])**2+(v[c,0]-v[a,1,::-1])**2
        val=.5+.5*np.sign((swapped-true).sum(-1)).mean(1)
        need(np.array_equal(val,r[tag]),'orientation '+tag)
    for d in range(2):
        for side in range(2):
            u=ij[:,side];w=ij[:,1-side]
            y=H[h[u,0,d]]-H[k[u,0,d]]
            for a0 in range(2):
                num=(y*H[h[w,a0,1-d]]).sum(1);den=(y*y).sum(1)
                fit.append(float(abs(res[:,side,d,a0,1]-num/den).max()))
    need(max(fit)<1e-8,'neighbor')
    # Check local overlap independently on the pooled 640 inputs, including both target and peer.
    blocks=[H]
    for l in [31,32,33]:blocks.append(act18(l)[0][:,s['b%d'%l][0],0].astype(float))
    W=np.concatenate(blocks,1)
    key=W[h[ij,0]]-W[k[ij,0]];key/=np.square(key).sum(-1,keepdims=True)
    actual=np.stack([(key[:,:,:,None,:]*W[h[ab][:,:,:,::-1].transpose(0,1,3,2)]).sum(-1)for ab in [ij,ij[:,::-1]]],-1)
    err=float(abs(actual-n['responses'][0,0]).max())
    need(err<1e-8,'full overlap')
    # Direct leave-family-out refit instead of sufficient statistics.
    obs=np.load(TR17/'local/projection.npz')['measured'][:,1,:2].astype(float)
    proj=s['proj'][:,0,:,:2].sum(1);x=proj[h[:,0]]-proj[k[:,0]]
    group=bygen17(m,te)
    def evaluate18(group,x,y):
        total=0.;loss=0.
        for fam in sorted(set(a[0]for a,_ in group)):
            train=[idx for (g,_),idx in group if g!=fam]
            w=max(0.,sum(np.mean(x[i]*y[i])for i in train)/sum(np.mean(x[i]**2)for i in train))
            for (g,_),idx in group:
                if g==fam:
                    loss+=np.mean((y[idx]-w*x[idx])**2);total+=np.mean(y[idx]**2)
        return float(1-loss/total)
    base=evaluate18(group,x,(obs[h[:,0]]-obs[k[:,0]])[:,::-1])
    need(abs(base-book(F18)['focus']['taxon_up'][0])<1e-9,'forecast')
    need(not book(F18)['anyPass'],'outcome')
    matched=[]
    for (fam,gen),idx in group:
        ids=[v for v in idx if ' 'in m['a'][v]['common']]
        matched.extend(list(itertools.combinations(ids,2)))
    a,c=np.array(matched).T
    g=defaultdict(list)
    for i,id0 in enumerate(a):g[group16(m,id0)].append(i)
    pred=evaluate18(list(g.items()),proj[h[a,0]]-proj[h[c,0]],(obs[h[a,1]]-obs[h[c,1]])[:,::-1])
    row=next(v for v in readcsv16(C18,'pairs.csv') if v['baseline']=='none'and v['method']=='panel' and v['task']=='up')
    need(abs(pred-float(row['R']))<1e-8,'paired contrast')
    checks=dict(evaluation=len(te),train=len(tr),source=len(p),independentOverlapMax=max(fit),panelOverlapMax=err,
       R=base,pairR=pred,pairs=len(matched),orientationRows=len(ij),codeChange='failed route -> route_fixed: output path and array name only')
    data=dict(phase=4518,scope=MODE15,receipt=None,parent=P17HASH,stages=stages,failedRoute=file_sha(orig/'local/index.json'),
        code={v.name:file_sha(v)for v in sorted(HERE.glob('p4518_*.py'))},checks=checks,
        limits='Pre-exposed. One model, one machine. Observations, matching and hypothetical local response only. No access to remote registry. No model intervention, parameter write, reloading, or new independent evidence.')
    if not path.exists():save(path,data)
    need(read(path)==data,'audit drift')
    print(parent.now(),file_sha(path),checks)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit18()
