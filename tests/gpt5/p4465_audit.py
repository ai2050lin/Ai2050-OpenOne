"""Independent CPU arithmetic and exact scoring replay on the original device's disk."""
import time,csv
import p4465_predict as p,p4465_trial as t,p4465_sources as g
from p4465_predict import (np,src,host,r,j,u,need,parent,save,read,Path,f64,file_sha,BASE,check_write,SCALES,digest)
import p4465_rank as h,p4465_outcome as out
from threadpoolctl import threadpool_limits
def bf(x):
    b=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((b+32767+((b>>16)&1))>>16).astype(np.uint16)
def tab(x):
    with x.open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))
def check_head(q,fore):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    ind=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    keys=['model.layers.34.mlp.down_proj.weight','model.norm.weight','lm_head.weight']
    ids=sum(q['design']['choices'],[])
    w=[]
    for key in keys:
        fn=ind[key]
        need(file_sha(parent.MDL/fn)==q['snapshot']['hashes'][fn],'identity')
        with safe_open(str(parent.MDL/fn),framework='pt',device='cpu') as f:
            val=f.get_tensor(key)
            sel=val[ids] if key==keys[2] else (val[:,9998] if key==keys[0] else val)
            w.append(sel.float().numpy().astype(float))
            del val,sel
    col,gamma,head=w
    weights=out.load(t.D/'weights.npz')
    need(np.array_equal(f64(weights['base']),col),'base column')
    with np.load(p.D/'origin.npz') as native:
        need(np.array_equal(native['column'],col) and np.array_equal(native['z'][:,-1],
             u.source('B34','product')[:,9998]),'source')
    for k,v in SCALES.items():
        need(np.array_equal(bf(col*(1+v)),weights[k]),'changed column')
    with np.load(p.D/'sensitivity.npz') as f:dh=f['all39'].astype(float)
    h40=f64(u.state(40)[:,1])
    s=(np.mean(h40**2,axis=1,keepdims=True)+1e-6)**-.5
    norm=s*gamma*(dh-s**2*h40*(dh*h40).mean(1,keepdims=True))
    projection=norm@head.T
    baselog=u.source('base','raw').astype(float)
    mismatch={}
    for k,v in SCALES.items():
        independent=f64(bf(baselog+v*projection))
        expected=fore[k+'_full'][:,4:]
        disagreements=int(np.count_nonzero(independent!=expected))
        need(disagreements/expected.size<.0005,'shadow coefficient')
        mismatch[k]=disagreements
    return dict(differences=mismatch,per_arm=int(projection.size))
@threadpool_limits.wrap(limits=2)
def audit():
    start=time.monotonic()
    path=BASE/'verification.json'
    check_write(BASE,2**24)
    def log(i):
        elapsed=time.monotonic()-start
        print(parent.now(),f'CPU audit {i}/9 elapsed={elapsed:.1f}s ETA={elapsed*(9-i)/max(i,1):.1f}s',flush=True)
    log(0)
    runs={}
    for i,mod in enumerate([p,t,g],1):
        plan=mod.design()[0]
        pf=read(mod.PF);idx=read(mod.D/'index.json')
        host.reviewed(plan,mod.ROOT,pf['preflight_id'])
        need(idx['run_id'] is None and idx['state']=='completed' and src.inventory(mod.D)==idx['files'],'artifacts')
        if mod!=g:
            meta=read(mod.D/'runtime.json')
            need(meta['plan']==file_sha(mod.PLAN) and meta['receipt']==file_sha(mod.PF),'runtime')
        runs[mod.__name__]=dict(start=idx['start'],end=idx['end'],plan=file_sha(mod.PLAN),files=len(idx['files']),
                              index=file_sha(mod.D/'index.json'),receipt=file_sha(mod.PF),preflight=pf['preflight_id'])
        log(i)
    p.verify_data()
    _,q,s=p.design()
    seal=read(t.D/'seal_before.json')
    need(seal['hashes']==read(t.PLAN)['analysis']['selection']['extra']['sealed'] and
        runs['p4465_predict']['end']<runs['p4465_trial']['start']<=seal['time'],'ordering')
    need(read(p.D/'selection.json')==s==read(t.D/'selection.json'),'exclusions')
    host.write(g.D,*g.scan(),first=False)
    log(4)
    host.write(p.D,*h.score(q,s,False),first=False)
    host.write(t.D,*out.score(q,s,False),first=False)
    log(5)
    obs=out.load(t.D/'observed.npz')
    pred=out.load(p.D/'prediction.npz')
    need(np.array_equal(obs['base'][:,4:],u.source('base','raw')) and
        np.array_equal(obs['base'][:,:4],u.source('base','scores')[:,11:15]),'native')
    checks=check_head(q,pred)
    log(6)
    with np.load(t.D/'states.npz') as f:
        for i in range(35,41):
            need(np.array_equal(f['base'+str(i)],u.state(i)[:,1]),'base states')
        for k in ['half','boost']:
            need(np.array_equal(f[k+'35'],f['last'+k.capitalize()+'35']) and
                 np.array_equal(f['base35'],f['pre'+k.capitalize()+'35']),'prefix equality')
    log(7)
    cuts=np.cumsum([0]+[len(v) for v in q['design']['choices']])
    def center(mat):
        y=np.column_stack([mat[:,4+a:4+b].max(1) for a,b in zip(cuts,cuts[1:])]).astype(float)
        return y-y.mean(1,keepdims=True)
    def strict(mat):
        return np.array([m[2]>m[3] and m[0] in q['design']['choices'][r0['gold']] for m,r0 in zip(mat,q['cases'],strict=True)])
    cohort=np.array([v['match']=='True' for v in tab(r.D/'cases.csv')])&strict(obs['base'])
    ranks=read(p.D/'risk.json')
    fields=tab(t.D/'pairs.csv')
    masks=h.subsets(q,s)
    base=center(obs['base'])
    for row in fields:
        mask=masks[row['group']]
        key=row['arm']
        name=key+'_'+row['method'] if row['method']!='base' else 'base'
        y=center(obs[key])
        forecast=center(pred[name])
        err=np.linalg.norm((y-forecast)[mask])/np.linalg.norm((y-base)[mask])
        need(abs(float(row['relative'])-err)<1e-10,'effect')
        hitset=ranks[name][row['group']]
        harmful=set(np.flatnonzero(cohort&mask&~strict(obs[key])))
        species={int(i//16) for i in harmful}
        need(int(row['lost'])==len(harmful) and int(row['hit'])==len(harmful.intersection(hitset['rows'])) and
             int(row['lost_species'])==len(species) and int(row['hit_species'])==len(species.intersection(hitset['species'])),'risk')
    log(8)
    check=read(t.D/'conclusion.json')
    for k in SCALES:
        group=[x for x in fields if x['arm']==k and x['group']=='main']
        z={x['method']:float(x['rmse']) for x in group}
        winner=min(z[b] for b in ['base','direct','scalar','flat'])
        need(abs(1-z['full']/winner-check['doses'][k]['gain'])<1e-12,'gain')
    result=dict(verified=True,scope='same machine CPU re-evaluation with saved outcomes; no independent GPU replication',
        runs=runs,script=file_sha(Path(__file__)),head_replay=checks,conditions=len(fields),
        trial=check,forecast=read(p.D/'conclusion.json'),sources=read(g.D/'conclusion.json'))
    if not path.exists():save(path,result)
    need(read(path)==result,'verification copy')
    log(9)
    print('verified',file_sha(path),checks)
if __name__=='__main__':audit()
