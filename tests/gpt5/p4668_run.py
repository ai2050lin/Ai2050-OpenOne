"""P4668. Compare matched residual interventions across origins, depths and horizons."""
from p4667_run import runner,s,t,ar,gpu,cpu,forward,replay
from p4668_base import *
import sys

def normalize(x):
    assert float(x.norm(dim=-1).min())>1e-12
    return t.nn.functional.normalize(x,dim=-1)

def upstream(x,pos,first,frozen):
    indices=gpu(frozen['idx'])
    writes=[]
    with s.layers(12) as (block,):
        for start in range(0,len(x),40):
            h=x[start:start+40]
            y,z=s.tapped(block,h)
            writes.append(z[ar(len(h)),pos[start:start+40]][:,indices])
            h.copy_(y)
        w=(t.cat(writes)-gpu(frozen['mean']))@block.mlp.down_proj.weight[:,indices].T
    error=float((w-w[first]).abs().max())
    assert error<.005,error
    bad=x.clone()
    bad[ar(len(x)),pos]-=w[first]
    return bad,error

def last_score(h):
    flat=h.reshape(-1,s.H)
    return t.cat([s.score(v[:,None],t.zeros(len(v),dtype=t.long,device='cuda'))
                  for v in flat.split(512)]).reshape(*h.shape[:-1],-1)

def get_groups(block,z,ids):
    weight=block.mlp.down_proj.weight
    return t.stack([z[:,g]@weight[:,g].T for g in ids])

def reference(tag,block,ids):
    with np.load(OLD/(tag[0]+'d')/'D20.npz') as doc:
        assert np.array_equal(cpu(ids),doc['ids'])
        groups=get_groups(block,gpu(doc['dz']),ids)
    return groups[:5].sum(0).norm(dim=-1).median(),normalize(groups[5].mean(0))

def design(rows):
    first={}
    bykey={(r['i'],r['role']):j for j,r in enumerate(rows)}
    offsets=[]
    for jump in range(4):
        ids=[]
        for v in rows:
            j=v['role']
            role=(j+jump)%2 if j<2 else 2+(j-2+jump)%4
            ids.append(bykey[v['i'],role])
        offsets.append(gpu(ids))
    return gpu([first.setdefault(v['i'],j) for j,v in enumerate(rows)]),t.stack(offsets)

def arms_for(k,groups,source,common,noise,transforms,dose,base):
    names=['zero']
    arms=[base]
    def add(key,w):
        names.append(key)
        arms.append(base+w)
    def exchange(key,w):
        for j,idx in enumerate(source):
            add(key+str(j),w[idx])
    for origin in layers:
        exchange(f'from{origin}_',normalize(groups[origin][:5].sum(0))*dose)
    local=groups[k]
    for j in [5,6]:
        exchange(f'group{j}_',normalize(local[j])*dose)
    target=normalize(local[:5].sum(0))*dose
    for j,(perm,sign) in enumerate(transforms):
        exchange(f'rot{j}_',target[:,perm]*sign)
    for j,unit in enumerate([common,*noise]):
        add(f'fixed{j}+',unit*dose)
        add(f'fixed{j}-',-unit*dose)
    for j in range(5):
        add('one'+str(j),normalize(local[j])*dose)
    add('raw2',local[2])
    return names,t.stack(arms)

def propagate(x,last,groups,source,dose,common,terminal):
    n=len(x)
    rng=t.Generator(device='cuda').manual_seed(4668)
    noise=normalize(t.randn(3,s.H,device='cuda',generator=rng))
    transforms=[(t.randperm(s.H,device='cuda',generator=rng),
                 t.randint(0,2,(s.H,),device='cuda',generator=rng)*2-1) for _ in range(3)]
    branches={}
    names={}
    maxerr=0.
    scores={}
    for k in range(20,40):
        if k>20:
            with s.layers(k) as (block,):
                _,mem=forward(block,x,last,True)
                for origin,arms in branches.items():
                    replay(block,arms,[0]*len(arms),last,mem)
                del mem
        if k in layers:
            names[k],branches[k]=arms_for(k,groups,source,common,noise,transforms,dose,x[ar(n),last])
        for origin,arms in branches.items():
            depth=k-origin
            if depth not in [0,2,5] and k!=39:
                continue
            pieces=[]
            for chunk in arms.split(4):
                pieces.append(cpu(last_score(terminal+(chunk-arms[0]))))
            scores[f'b{origin}d{depth}']=np.concatenate(pieces)
            if k==39:
                maxerr=max(maxerr,float((last_score(arms[0])-last_score(terminal)).abs().max()))
        t.cuda.synchronize()
        t.cuda.empty_cache()
        s.log('propagate B'+str(k),40+int((k-20)*3))
    assert maxerr<.005,maxerr
    assert names[20]==names[28]==names[34]
    return scores,names[20],maxerr

@t.no_grad()
def run():
    tag=s.tag
    doc=read(B/(tag+'.json'))
    rows=doc['rows']
    first,source=design(rows)
    frozen=np.load(OLD/(tag[0]+'d')/'freeze.npz')
    pos=gpu([v['pos']for v in rows])
    s.cols+=doc['extra']
    s.init_scores()
    x,last=runner.inputs([v['ids']for v in rows])
    s.log('inputs '+str(len(x)),1)
    for k in range(12):
        s.fwd(x,k,40)
        s.log('B'+str(k),k+1)
    bad,err=upstream(x,pos,first,frozen)
    groups={}
    for k in range(13,40):
        with s.layers(k)as (block,):
            if k in layers:
                z,_=forward(block,x,last,False)
                b,_=forward(block,bad,last,False)
                ids=gpu(frozen[f'D{k}'])
                groups[k]=get_groups(block,z-b,ids)
                if k==20:
                    dose,common=reference(tag,block,ids)
                    origin=bad.clone()
                del z,b
            else:
                for state in (x,bad):
                    for chunk in state.split(40):
                        chunk.copy_(s.block(block,chunk))
                del state,chunk
        s.log('base B'+str(k),k)
    terminal=bad[ar(len(x)),last]
    natural=cpu(s.score(x,last))
    damaged=cpu(last_score(terminal))
    del x,bad
    t.cuda.empty_cache()
    scores,names,replay_error=propagate(origin,last,groups,source,dose,common,terminal)
    audit=dict(fixed=err,replay=replay_error,dose=float(dose))
    lookup={v['text']:j for j,v in enumerate(rows)}
    old=[v for v in read(OLD/(tag+'.json'))['rows']if not v['dev']]
    test=[i for i,v in enumerate(old)if v['frame']=='B']
    at=[lookup[old[i]['text']]for i in test]
    with np.load(OLD/(tag[0]+'t')/'effects.npz')as saved:
        audit['native']=float(abs(natural[at,:13]-saved['clean'][test]).max())
        audit['ablated']=float(abs(damaged[at,:13]-saved['bad'][test]).max())
        prev=saved['values'][list(saved['names']).index('D34save2'),test]
        audit['restore']=float(abs(scores['b34d5'][names.index('raw2'),at,:13]-prev).max())
    write(s.out/'audit.json',audit)
    assert all(v<.005 for k,v in audit.items()if k!='dose'),audit
    assert all(np.isfinite(a).all()for a in scores.values())
    np.savez(s.out/'effects.npz',**scores,natural=natural,damaged=damaged,source=cpu(source),names=names,
             common=cpu(common),norms=cpu(t.stack([groups[k].norm(dim=-1)for k in layers])))
if __name__=='__main__':
    runner.B=B
    for k,h in read(B/'seal.json').items():assert sha(ROOT/k)==h,k
    runner.start(run)
