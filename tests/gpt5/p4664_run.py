"""Fixed B8–12 V, factorial hs14 restoration and controlled late reads."""
from p4664_base import *
import p4612_base as runner
from p4663_map import Panel,s,t
from p4663_run import kv_swap
import sys

def advance(layer,x):
    for chunk in x.split(48):
        chunk.copy_(s.block(layer,chunk))

def capture(layer,x,keys):
    bank={key:[] for key in keys}
    def save(key):
        def hook(module,args,value):
            bank[key].append(value)
        return hook
    hooks=[getattr(layer.self_attn,key+'_proj').register_forward_hook(save(key)) for key in keys]
    try:
        advance(layer,x)
    finally:
        for hook in hooks:hook.remove()
    return {key:t.cat(values) for key,values in bank.items()}

def initial(p):
    n=len(p.rec)
    x=p.x[t.cat([p.rec,p.other])]
    del p.x
    ids=t.arange(n,device='cuda')
    for k in range(14):
        with s.layers(k) as (layer,):
            if k==8:bad=x[:n].clone()
            if 8<=k<=12:
                source=capture(layer,x,'v')
                kv_swap(layer,bad,p,(None,source['v']),ids+n,'V')
            else:
                advance(layer,x)
                if k==13:advance(layer,bad)
        if k%3==0:s.log('upstream B'+str(k),2+k)
    return x[:n].clone(),bad

def restore_layout(p,clean,bad):
    pos=t.arange(s.W,device='cuda')
    name=p.span[p.rec]
    length=name.sum(1)
    end=p.last[p.rec]-4
    assert t.equal(end,p.starts[p.rec]+length)
    assert set(length.tolist())=={2,3}
    role=t.where(name,5,pos-end[:,None])
    bit=t.where((role>=0)&(role<6),1<<role.clamp(0,5),0)
    # Remove padding from bit 5.
    bit=t.where(pos<=p.last[p.rec,None],bit,0)
    parts=pos-p.starts[p.rec,None]
    piece=t.where(name,1<<parts.clamp(0,2),0)
    result=t.empty((76,*clean.shape),device='cuda')
    for mask in range(64):
        result[mask]=t.where((bit&mask).bool()[:,:,None],clean,bad)
    for q in range(2):
        for subset in range(1,7):
            restore=((piece&subset)>0)|((bit>0)&(bit<32)&bool(q))
            result[64+6*q+subset-1]=t.where(restore[:,:,None],clean,bad)
    np.save(s.out/'length.npy',length.cpu().numpy())
    return result

def route_step(layer,mix,ref,mask,segment):
    # Layout [question source, 16 window masks + K-only + V-only, recipient].
    for iq in range(2):
        for m in range(18):
            x=mix[iq,m]
            keys=('kv' if m<16 and m&(1<<segment) else 'k' if m==16 else 'v' if m==17 else '')
            for j,chunk in enumerate(x.split(48)):
                sl=slice(j*48,(j+1)*48)
                hooks=[]
                for key in keys:
                    def patch(module,args,z,key=key):
                        return t.where(mask[sl,:,None],ref[key][sl],z)
                    hooks.append(getattr(layer.self_attn,key+'_proj').register_forward_hook(patch))
                try:chunk.copy_(s.block(layer,chunk))
                finally:
                    for hook in hooks:hook.remove()

def score(x,last):
    scores=[]
    for arm in x.flatten(0,x.ndim-4):
        scores.append(s.score(arm,last))
    return t.stack(scores).view(*x.shape[:-2],11).cpu().numpy()

@t.no_grad()
def run():
    s.init_scores()
    p=Panel()
    clean,bad=initial(p)
    name=p.span[p.rec]
    last=p.last[p.rec]
    np.savez(s.out/'boundary.npz',clean=clean.cpu().numpy(),bad=bad.cpu().numpy(),last=last.cpu().numpy(),span=name.cpu().numpy())
    state=restore_layout(p,clean,bad)
    mix=state[[0,31]][:,None].expand(-1,18,-1,-1,-1).clone()
    for k in range(14,40):
        with s.layers(k) as (layer,):
            bank=capture(layer,clean,'kv')
            advance(layer,state.flatten(0,1))
            route_step(layer,mix,bank,name,int(k>=20)+int(k>=26)+int(k>=32))
        if k in (19,25,31,39):
            np.save(s.out/f'stage{k}.npy',score(state[:64],last))
        s.log('factorial B'+str(k),15+int(83*(k-13)/26))
    y=score(state,last)
    routes=score(mix,last)
    assert np.isfinite(y).all() and np.isfinite(routes).all()
    previous=np.load(old/(s.tag[0]+'r')/'scores.npz')
    tests={k:float(np.max(abs(y[j]-previous[k]))) for k,j in
           [('corrupt',0),('last',16),('name',32),('question',31),('full',63)]}
    tests['closed']=float(np.max(abs(routes[:,0]-y[[0,31]])))
    tests['open']=float(np.max(abs(routes[:,15]-y[[32,63]])))
    np.savez(s.out/'scores.npz',pos=y,route=routes)
    write(s.out/'checks.json',tests)
    assert max(tests.values())<.005,tests

if __name__=='__main__':
    runner.B=B
    for f,h in read(B/'seal.json').items():
        if 'model-' not in f:assert sha(ROOT/f)==h,f
    runner.start(run)
