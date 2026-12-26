"""Causal attention switch for all post-name queries. Every branch starts at cached hs14."""
from p4658_rescue import projection,readfield,patch
from p4656_early import *
from p4659_base import B as home59,O58,code
def launch59(fn):
    screen.Z=home59
    runjob(fn)
def begin59():
    s.init_scores()
    step=s.out.name[1]
    files={p.name:sha(p)for p in code.glob('p4659_*.py')}
    for name in (['material']if step=='2'else ['material','forecast']if step=='3'else []):
        for k,h in read(home59/(name+'.json')).items():assert sha(ROOT/k)==h,k
    write(s.out/'phase.json',dict(code=files,forecast=sha(home59/'forecast.json')if step=='3'else None))
def masks(name,last):
    pos=t.arange(s.W,device=C)
    future=pos[None,:]>pos[:,None]
    suffix=pos[None,:]>=last[:,None]-4
    forbid=future[None]|(suffix[:,:,None]&name[:,None,:])
    return t.zeros(forbid.shape,device=C).masked_fill(forbid,float('-inf'))[:,None]
def propagate(batch,ends,mask,split):
    for k in range(14,40):
        with s.layers(k) as (layer,):
            for start,stop in [(0,split),(split,len(batch))]:
                for i in range(start,stop,40):
                    sl=slice(i,min(stop,i+40))
                    h=batch[sl]
                    if start==0:
                        z=s.block(layer,h)
                    else:
                        z=layer(h,position_embeddings=s.rot,attention_mask=mask[i-split:sl.stop-split],use_cache=False)
                    h.copy_(z)
        if k%2==0:s.log('attention switch B'+str(k),10+int((k-13)*88/26))
    return arr(s.score(batch,ends))
def steps(d,v,test):
    choices={'native':d,'erase':0*d,'dp':d/8,'dm':-d/8,'vp':v/8,'vm':-v/8}
    if test:
        choices.update(dp2=d/16,dm2=-d/16,vp2=v/16,vm2=-v/16)
    return choices
@t.no_grad()
def run():
    begin59()
    test=s.out.name[1]=='3'
    base=home59 if test else O58
    inputs=read(base/(s.tag+'.json'))
    rows=inputs if test else inputs[376:]
    pairs=read(base/'pairs.json')
    num=len(pairs)
    src=base/(s.tag[0]+('2' if test else '1'))
    for k,h in read(src/'done.json').items():assert sha(src/k)==h
    ix=np.arange(len(rows)).reshape(2,-1,2)[:,[p['index']for p in pairs]].ravel()
    x,_,_=tensors(inputs)
    del x
    selected=[rows[i] for i in ix[1::2]]
    span=s.span(selected)
    last=t.tensor([len(r['ids'])-1 for r in selected],device=C)
    paired=t.arange(2*num,device=C)^1
    assert t.equal(span,span[paired]) and t.equal(last,last[paired])
    state=t.tensor(readfield(src,'in14',ix[1::2]),device=C)
    swap=t.where(span[:,:,None],state[paired],state)
    write13=readfield(src,'write',ix).reshape(2,num,2,-1).astype(float)
    r=projection(write13[:,:,1]-write13[:,:,0])
    d=(r-r[:,np.arange(num)^1])/2
    v=d[::-1]
    fixed=steps(d,v,test)
    specs=[]
    for mode in ['open','swap','off','offSwap']:
        options=fixed.copy()
        if mode=='offSwap':
            options={k:fixed[k] for k in ('native','vp')}
        if mode=='open' and test:
            options.update(quarter=v/4,negative=-v/4,half=v/2,full=v,own=d/4)
            forecast=read(home59/'methods.json')
            for key,alpha in zip(forecast,np.load(home59/(s.tag+'_forecast.npy'))[...,2]):
                options[key]=alpha[...,None]*v
        for key,delta in options.items():specs.append((mode,key,delta))
    split=sum(1 for m,k,_ in specs if not m.startswith('off'))
    batch=t.empty((len(specs),len(state),s.W,s.H),device=C)
    for i,(mode,key,delta) in enumerate(specs):
        batch[i].copy_(swap if mode in ('swap','offSwap') else state)
        patch(batch[i],last,delta-d)
    write(s.out/'spec.json',[m+'_'+k for m,k,_ in specs])
    mask=masks(span,last).repeat(len(specs)-split,1,1,1)
    s.log('all switches prepared',9)
    z=propagate(batch.flatten(0,1),last.repeat(len(specs)),mask,split*len(state))
    out={m+'_'+k:row for (m,k,_),row in zip(specs,z.reshape(len(specs),2,num,11))}
    ref=np.load(src/'scores.npy').reshape(-1,11)[ix[1::2]]
    replay=float(abs(out['open_native'].reshape(-1,11)-ref).max())
    blocked=max(float(abs(out['off_'+k]-out['offSwap_'+k]).max())for k in ['native','vp'])
    assert np.isfinite(z).all()and max(replay,blocked)<.002,(replay,blocked)
    np.savez(s.out/'out.npz',**out)
    np.save(s.out/'d.npy',d.astype('f'))
    write(s.out/'errors.json',dict(replay=replay,blocked=blocked))
    s.log(str([replay,blocked]),99)
if __name__=='__main__':launch59(run)
