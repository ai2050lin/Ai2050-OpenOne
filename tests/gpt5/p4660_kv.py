"""Interchange natural name projections only. Recompute queries and downstream states."""
from p4656_early import *
from p4658_rescue import projection,patch
import p4660_design as design
home60=design.B

def launch60(fn):
    screen.Z=home60
    runjob(fn)

def begin60():
    s.init_scores()
    stage=s.out.name[1]
    proofs={}
    for doc in {'1':[],'2':['material'],'3':['material','forecast']}[stage]:
        file=home60/(doc+'.json')
        for k,h in read(file).items():assert sha(ROOT/k)==h,k
        proofs[doc]=sha(file)
    write(s.out/'phase.json',dict(proofs=proofs,code={p.name:sha(p)for p in design.code.glob('p4660_*.py')}))

def project_step(layer,batch,span,donors,which,n):
    # Causal name prefixes never depend on edits to the later question.
    # Cache their unperturbed K,V before any intervention.
    cache=[]
    def collect(module,args,out):
        cache.append(out)
    modules=triple(layer)[1:]
    hooks=[m.register_forward_hook(collect) for m in modules]
    try:
        result=s.block(layer,batch[:n])
    finally:
        for hook in hooks:hook.remove()
    batch[:n].copy_(result)
    for start in range(n,len(batch),56):
        sl=slice(start,start+56)
        hooks=[]
        for bit,(module,bank) in enumerate(zip(modules,cache)):
            take=(which[sl]&(1<<bit))!=0
            mask=span[sl]&take[:,None]
            def replace(m,args,out,mask=mask,bank=bank):
                return t.where(mask[:,:,None],bank[donors[sl]],out)
            hooks.append(module.register_forward_hook(replace))
        try:
            batch[sl].copy_(s.block(layer,batch[sl]))
        finally:
            for hook in hooks:hook.remove()

@t.no_grad()
def run():
    begin60()
    test=s.out.name[1]=='3'
    base,src,rows=design.locations(s.tag,test)
    design.check(src)
    pairs=read(base/'pairs.json')
    num=len(pairs)
    n=2*num
    ids=np.arange(len(rows)).reshape(2,-1,2)[:,[a['index']for a in pairs]].ravel()
    x,_,_=tensors(rows)
    del x
    selected=[rows[k]for k in ids[1::2]]
    spans=s.span(selected)
    last=t.tensor([len(r['ids'])-1 for r in selected],device=C)
    def readfield(key,idx):return np.load(src/(key+'.npy'),mmap_mode='r')[idx]
    state=t.tensor(readfield('in14',ids[1::2]),device=C)
    w=readfield('write',ids).reshape(2,num,2,-1).astype(float)
    r=projection(w[:,:,1]-w[:,:,0])
    d=(r-r[:,np.arange(num)^1])/2
    v=d[::-1].reshape(n,-1)
    d=d.reshape(n,-1)
    probes=np.load(home60/(s.tag+'_probes.npy'))
    refs=np.load(home60/('test_refs.npy' if test else 'train_refs.npy')).reshape(n,3)
    own=np.arange(n)
    ref=np.where(refs<0,own[:,None],refs+num*(own[:,None]//num))
    valid=np.tile([a['both']for a in pairs],2)&(refs[:,2]>=0)
    # Table rows are contiguous within each condition. Missing references are masked in analysis.
    blocks=[]
    def add(name,donor,bit,delta=None,subset=None):
        idx=own if subset is None else subset
        blocks.append((name,idx,donor[idx],bit,delta))
    for group in range(-1,3):
        donor=own if group==-1 else ref[:,group]
        for bit in ([0] if group==-1 else [1,2,3]):
            name='open' if group==-1 else f'r{group}_{bit}'
            add(name+'_natural',donor,bit)
            add(name+'_erase',donor,bit,-d)
            add(name+'_plus',donor,bit,v/8-d)
            add(name+'_minus',donor,bit,-v/8-d)
    add('explicit',ref[:,0],0)
    for name,donor,bit in [('base',own,0),('other',ref[:,2],3)]:
        for i,p in enumerate(probes):
            for sign in [-1,1]:
                add(f'{name}_{i}_{sign}',donor,bit,sign*p/8-d,own[valid])
    count=sum(len(block[1])for block in blocks)
    batch=t.empty((count,s.W,s.H),device=C)
    def index(parts):return t.as_tensor(np.concatenate(parts),device=C,dtype=t.long)
    target=index([a[1]for a in blocks])
    donors=index([a[2]for a in blocks])
    which=index([np.full(len(idx),bit)for _,idx,_,bit,_ in blocks])
    span=spans[target]
    assert t.equal(span,spans[donors]) and t.equal(last[target],last[donors])
    ends=last[target]
    offsets={}
    offset=0
    for name,idx,_,bit,delta in blocks:
        sl=slice(offset,offset+len(idx))
        batch[sl]=state[target[sl]]
        if delta is not None:patch(batch[sl],ends[sl],delta[idx])
        if name=='explicit':
            batch[sl]=t.where(span[sl,:,None],state[donors[sl]],batch[sl])
        offset+=len(idx)
        offsets[name]=[sl.start,sl.stop]
    write(s.out/'spec.json',offsets)
    s.log('assembled '+str(count),8)
    for k in range(14,40):
        with s.layers(k)as (layer,):
            project_step(layer,batch,span,donors,which,n)
        if k%2==0:s.log('K/V B'+str(k),8+int(90*(k-13)/26))
    y=arr(s.score(batch,ends))
    assert np.isfinite(y).all()
    data={k:y[a:b]for k,(a,b) in offsets.items()}
    natural=np.load(src/'scores.npy').reshape(-1,11)[ids[1::2]]
    errors={'replay':float(abs(data['open_natural']-natural).max()),
            'joint':float(abs(data['explicit']-data['r0_3_natural']).max())}
    if not test:
        oldout=np.load(design.O59/(s.tag[0]+'1/out.npz'))
        errors['prior']=max(float(abs(data[p+'_'+a]-oldout[q+'_'+b].reshape(n,11)).max())
              for p,q in [('open','open'),('r0_3','swap')]
              for a,b in [('natural','native'),('erase','erase'),('plus','vp'),('minus','vm')])
    write(s.out/'errors.json',errors)
    assert max(errors.values())<.002,errors
    np.savez(s.out/'scores.npz',**data)
    np.save(s.out/'valid.npy',valid)
    np.save(s.out/'d.npy',d.astype('f'))
    s.log(str(errors),99)
if __name__=='__main__':launch60(run)
