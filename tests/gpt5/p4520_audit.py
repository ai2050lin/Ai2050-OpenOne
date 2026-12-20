"""Local P4520 checks. Reassemble scores using primal ridge, direct distances, and raw model rows."""
import numpy
import p4517_base
from p4520_suffix import *
from p4520_units_fixed import B20,DB20,Y20
def audit20():
    from scipy.spatial.distance import cdist
    from safetensors import safe_open
    q=prior20()
    roots=[E20,G20,X20,F20,M20,C20,B20,Y20,N20,L20]
    stages={r.name:check20(r) for r in roots}
    for r in roots:
        x=read(r/'offline_plan.json')
        need(x['snapshot']==q['snapshot']and all(stages[k]==v for k,v in x['inputs'].items()),r.name)
    failed={}
    for label,message in [('mapping','ValueError: old protocol'),('units',"multiple values for keyword argument 'energy'")]:
        r=BASE20/label;ix=read(r/'local/index.json');plan=read(r/'offline_plan.json')
        need(ix['state']=='failed' and message in ix['error'] and ix['files']==src.inventory(r/'local'),'attempt')
        need(ix['plan']==file_sha(r/'offline_plan.json')==digest(plan) and all(file_sha(HERE/k)==v for k,v in plan['code'].items()),'failed plan')
        orig=(HERE/f'p4520_{label}.py').read_text('utf8')
        fix=orig.replace('def unit20',"M20=BASE20/'mapping_fixed'\ndef unit20").replace("'nativeV':'native'","'nativeV':'equal'").replace("BASE20/'units'","BASE20/'units_fixed'").replace('merit=merit,energy=energy','merit=merit,energyValues=energy')
        need(fix==(HERE/f'p4520_{label}_fixed.py').read_text('utf8'),'fix')
        failed[label]=file_sha(r/'local/index.json')
    for folder in [D20,DB20]:
        runtime=read(folder/'runtime.json')
        need(runtime['offline'] and runtime['plan']==file_sha(folder.parent/'offline_plan.json') and runtime['runtime']==b.runtime_identity(),'offline')
    need(read(D20/'index.json')['end']<read(DB20/'index.json')['start'],'serial')
    m,z,f,_,_,p,h,_,tr,te=setup18()
    fam=lambda items:set(m['a'][j]['family']for j in items)
    need(len(fam(te))==38 and len(fam(tr))==18 and not fam(tr)&fam(te),'families')
    addr=np.load(E20/'local/panel.npz')['addr']
    W,eps=weight20(q)
    def scaled(l):
        x=raw20(m,p,l).astype(float)
        return x/np.sqrt((x*x).mean(1,keepdims=True)+eps)
    value=scaled(29)@W.T
    raw=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    i,t=np.where(addr>=0)
    err=float(np.linalg.norm(value[addr[i,t]]-raw[i,t])/np.linalg.norm(raw[i,t]))
    need(err<.01 and abs(err-book(X20)['finalError'])<1.e-7,'value')
    # Compute 128 columns by explicit down-projection rows and real gamma-scaled V.
    folder=grid.parent.MDL;key='model.layers.27.mlp.down_proj.weight'
    file=read(folder/'model.safetensors.index.json')['weight_map'][key]
    need(file_sha(folder/file)==q['snapshot']['hashes'][file],'shard')
    with safe_open(str(folder/file),framework='pt',device='cpu')as sf:
        col=np.load(Y20/'local/panel.npz')['focus'][:128]
        down=sf.get_tensor(key)[:,col.tolist()].float().numpy().astype(float)
    coeff=np.load(DB20/'connection.npz')['coeff'][col]
    dev=float(np.linalg.norm(W@down-coeff.T)/np.linalg.norm(coeff))
    need(dev<1.e-5,'columns')
    pooled=scaled(12)
    means=np.array([pooled[addr[j,r['spans']['N']]].mean(0)for j,r in enumerate(p)])
    original=np.load(F20/'local/panel.npz')['hs12']
    precision=float(np.linalg.norm(means-original)/np.linalg.norm(means))
    need(precision<1.e-7,'stored mean precision')
    hs=means.astype(np.float32).astype(float)[h]
    x=hs[te]-hs[tr].mean(0)
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    hit=np.ones(len(te),bool);sim=[]
    for d in [0,1]:
        dist=cdist(x[:,0,d],x.reshape(-1,5120),'sqeuclidean').reshape(len(te),len(te),2,2)
        sim.append(1-dist*.5)
        mat=dist[:,:,1,1-d]
        hit&=(mat.argmin(0)==np.arange(len(te)))&(mat.argmin(1)==np.arange(len(te)))
    sim=np.stack(sim,axis=1)
    guard=[v for v in readcsv16(N20)if v['method']=='hs12']
    tax={m['a'][j]['taxon']:i for i,j in enumerate(te)}
    count=0;total=0
    for v in guard:
        a,c=tax[v['A']],tax[v['B']]
        own=min(sim[a,:,a].min(),sim[c,:,c].min())
        other=max(abs(sim[a,:,c]).max(),abs(sim[c,:,a]).max())
        need(abs(other-float(v['peer']))<1.e-8 and abs(own-min(float(v['minA']),float(v['minB'])))<1.e-8,'peer')
        count+=int(hit[a]and hit[c]);total+=int(own>=.5 and other<=.1)
    need((len(guard),int(hit.sum()),count,total)==(1293,118,107,0),'selection')
    # Solve in the 128-dimensional feature space. Re-form each matched pair without reading reduced MSE.
    target=z[f[:,:,[1,4]],:11].astype(float);target-=target.mean(-1,keepdims=True)
    last=raw[np.arange(len(p)),[r['pos'][0]for r in p]][h]
    results={};tab=readcsv16(L20,'pairs.csv')
    for a,name in enumerate(['science','common']):
        forecasts=[]
        for d in [0,1]:
            u=last[:,a,d]-last[tr,a,d].mean(0)
            u/=np.linalg.norm(u,axis=-1,keepdims=True)
            xx=np.eye(128);xy=np.zeros((128,22))
            for _,g in bygen17(m,tr):
                X=u[g]-u[g].mean(0);Y=target[g,:,1-d].reshape(len(g),22)
                xx+=X.T@X/len(g);xy+=X.T@(Y-Y.mean(0))/len(g)
            forecasts.append((u@np.linalg.solve(xx,xy)).reshape(len(u),2,11))
        pred=np.stack(forecasts,2)
        for mask in ['all','both']:
            acc=[];n=0
            def signature(j):
                return [(p[k]['ids'][p[k]['pos'][0]],len(p[k]['spans']['N']))for k in h[j,a]]
            for _,g in bygen17(m,te):
                pairs=[(j,k)for j,k in itertools.combinations(g,2)if mask=='all' or signature(j)==signature(k)]
                if not pairs:continue
                n+=len(pairs);u,v=np.array(pairs).T
                truth=target[u,:,::-1]-target[v,:,::-1]
                err0=truth-pred[u]+pred[v]
                acc.append([(x*x).mean((0,2,3))for x in [err0,truth]])
            E,D=np.sum(acc,0);R=1-E/D
            for t,other in enumerate(['science','common']):
                row=next(r for r in tab if r['source']==name and r['target']==other and r['scope']==mask and r['method']=='finalV')
                need(abs(float(row['R'])-R[t])<1.e-10 and n==int(row['pairs']),'primal')
            results[name+'_'+mask]=dict(n=n,R=R.tolist())
    checks=dict(rows=len(p),positions=len(i),relativeV=err,relativeColumns=dev,relativeMean=precision,both=int(hit.sum()),pairs=count,passed=total,primal=results)
    data=dict(phase=4520,scope=MODE15,receipt=None,parent=P19HASH,stages=stages,failed=failed,
       code={v.name:file_sha(v)for v in sorted(HERE.glob('p4520_*.py'))},checks=checks,
       limits='Already inspected English flower data. Local recomputations, no independent node or causal or edit result. B27, hs12, suffix contrasts exploratory.')
    path=BASE20/'audit.json'
    if not path.exists():save(path,data)
    need(read(path)==data,'audit drift')
    print(parent.now(),file_sha(path),checks)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit20()
