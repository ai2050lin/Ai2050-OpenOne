"""Cross focus swaps and exact last-position vector-Jacobian products."""
import sys
from p4667_run import s,t,runner,gpu,cpu,ar,forward,Cache
from p4668_run import normalize,last_score,get_groups
from p4669_base import *

def apply_last(block,x,positions,kv,ids):
    end=positions[ids]
    cache=Cache(kv,ids,end)
    allowed=ar(s.W)[None,:]<=end[:,None]
    rotation=tuple(v[0,end][:,None,:] for v in s.rot)
    y=block(x[:,None],position_embeddings=rotation,past_key_values=cache,
            attention_mask=allowed[:,None,None,:],use_cache=False)
    return y[:,0]

def persist(folder,k,mem):
    check_write(folder,2<<30)
    kv=[]
    for label,chunks in zip(['k','v'],zip(*mem)):
        values=t.cat(chunks).contiguous()
        np.save(folder/f'{label}{k}.npy',cpu(values))
        kv.append(values)
    return kv

def branch_set(block,x,z,ids,probe,dose):
    opposite=ar(len(x))^1
    middle=(x+x[opposite])*.5
    delta=get_groups(block,(z-z[opposite])*.5,ids)
    combined=delta[:5].sum(0)
    length=combined.norm(dim=-1,keepdim=True)
    names=['natural','swap','mid','full','joint','broad','active','plus','minus']
    ys=[x,x[opposite],middle,middle+(x-x[opposite])*.5,middle+combined,
        middle+delta[5],middle+delta[6],x+dose*probe,x-dose*probe]
    for j in range(5):
        names.append('role'+str(j))
        ys.append(middle+delta[j])
    for j in range(3):
        perm=t.randperm(s.H,device='cuda')
        sign=t.randint(0,2,(s.H,),device='cuda')*2-1
        names.append('shuffle'+str(j))
        ys.append(middle+combined[:,perm]*sign)
    names.extend(['matchedBroad','matchedActive'])
    ys.extend([middle+normalize(v)*length for v in delta[5:]])
    return names,t.stack(ys),cpu(delta.norm(dim=-1)),cpu(length[:,0])

def decompose_step(block,prev,end,last,kv,grad):
    g1=t.empty_like(prev)
    g0=t.empty_like(prev)
    err=0.
    for ids in ar(len(prev)).split(256):
        mid=[]
        hook=block.post_attention_layernorm.register_forward_pre_hook(lambda m,a:mid.append(a[0]))
        try:
            with t.enable_grad():
                x=prev[ids].detach().requires_grad_(True)
                y=apply_last(block,x,last,kv,ids)
                dx,dm=t.autograd.grad(y,(x,mid[0]),grad[ids])
        finally:
            hook.remove()
        g0[ids]=dx
        g1[ids]=dm[:,0]
        err=max(err,float((end[ids]-y.detach()).norm(dim=1).div(end[ids].norm(dim=1)).max()))
    return g0,g1,err

def contrast(a):
    v=a.view(-1,2,2,2,s.H)
    return ((v[:,:,:,0]-v[:,:,:,1])*.5).mean(2)

@t.no_grad()
def run():
    doc=read(B/(s.tag+'.json'))
    rows=doc['rows']
    folder=B/('cache_'+s.out.name)
    folder.mkdir()
    frozen=np.load(P/'p4667'/(s.tag[0]+'d')/'freeze.npz')
    with np.load(OLD/s.tag[0]/'effects.npz')as old:
        probe=gpu(old['common'])
    dose=read(OLD/s.tag[0]/'audit.json')['dose']
    s.cols+=doc['extra']
    s.init_scores()
    x,last=runner.inputs([v['ids']for v in rows])
    n=len(rows)
    ix=ar(n)
    pos=gpu([v['pos']for v in rows])
    audit={}
    states={}
    active={}
    norms={}
    s.log('inputs '+str(n),1)
    for k in range(40):
        if k<20:
            s.fwd(x,k,48)
            if k==12:
                h=x[ix,pos].reshape(-1,8,s.H)
                audit['prefix']=float(abs(h-h[:,:1]).max())
                assert audit['prefix']<.005,audit
                del h
        else:
            with s.layers(k)as (block,):
                z,mem=forward(block,x,last,k>20)
                if k>20:
                    kv=persist(folder,k,mem)
                    del mem
                    for branch in active.values():
                        for batch in branch:
                            for ids in ix.split(512):
                                batch[ids]=apply_last(block,batch[ids],last,kv,ids)
                    del kv,batch,branch
                state=x[ix,last]
                np.save(folder/f'x{k}.npy',cpu(state))
                if k in layers:
                    ids=gpu(frozen['D'+str(k)])
                    names,active[k],norms[str(k)],norms['all'+str(k)]=branch_set(block,state,z,ids,probe,dose)
                    np.savez(s.out/f'group{k}.npz',ids=cpu(ids),products=cpu(z[:,ids.flatten()]))
                del z,state
        t.cuda.synchronize()
        t.cuda.empty_cache()
        s.log('forward B'+str(k),1+int(69*(k+1)/40))
    h=x[ix,last]
    del x
    natural=last_score(h)
    effects={}
    for k in layers:
        val=last_score(active[k])
        effects['b'+str(k)]=cpu(val)
        audit['replay'+str(k)]=float((val[[0,3]]-natural).abs().max())
        assert audit['replay'+str(k)]<.005,audit
        del val
    np.savez(s.out/'scores.npz',natural=cpu(natural),names=names,dose=dose,**effects)
    np.savez(s.out/'norms.npz',**norms)
    del active
    t.cuda.empty_cache()
    with t.enable_grad():
        final=h.detach().requires_grad_(True)
        score=last_score(final)
        grad=t.autograd.grad((score[:,8]-score[:,4]).sum(),final)[0]
    parts=[]
    errors=[]
    axes=[]
    probe_values={}
    for k in range(39,19,-1):
        axes.append(cpu(contrast(grad)))
        if k in layers or k==39:
            np.save(s.out/f'gradient{k}.npy',cpu(grad))
            probe_values[str(k)]=cpu((grad@probe)*dose)
        if k==20:break
        prev=gpu(np.load(folder/f'x{k-1}.npy'))
        kv=[gpu(np.load(folder/f'{z}{k}.npy')) for z in 'kv']
        with s.layers(k)as (block,):
            start,mid,err=decompose_step(block,prev,h,last,kv,grad)
        parts.append(cpu(t.stack([contrast(start-mid),contrast(mid-grad)])))
        errors.append(err)
        grad,h=start,prev
        del kv,mid,start,prev
        t.cuda.empty_cache()
        s.log('VJP B'+str(k),71+int((40-k)*28/19))
    audit['relative_state_error']=max(errors)
    write(s.out/'audit.json',audit)
    assert max(errors)<.005 and np.isfinite(axes).all() and np.isfinite(parts).all()
    np.savez(s.out/'formation.npz',axes=np.stack(axes),parts=np.stack(parts),errors=errors,**probe_values)

if __name__=='__main__':
    runner.B=B
    for path,h in read(B/'seal.json').items():
        assert sha(ROOT/path)==h,path
    runner.start(run)
