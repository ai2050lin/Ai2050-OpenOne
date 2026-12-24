"""Layer and token resolved trace. No model state is changed."""
from p4610_base import *
@t.no_grad()
def run():
    assert s.tag=='qwen'
    p=pref();assert all(len(a)==4 for a in p[1:])
    rows=[s.doc['rows'][i*16+j] for i in range(32) for j in [0,6]]
    ids=[a+r['ids'] for a in p for r in rows]
    write(s.out/'rows.json',dict(ids=ids,prefix=p))
    x,last=inputs(ids);s.init_scores()
    valid=t.arange(s.W,device='cuda')<=last[:,None]
    # Six distinct first tokens, two repeated third positions and an original example for each template.
    pick=[0,48,64,128,192,256]
    h=[x[pick,:3].cpu().numpy()];parts=[];stats=[];peaks=[]
    for j in range(40):
        stat=[];inds=[]
        with s.layers(j)as L:
            l=L[0];hooks=[];taps={}
            def hook(k):
                def fn(mod,a,y):taps[k]=y
                return fn
            for k,mod in [('o',l.self_attn.o_proj),('gate',l.mlp.gate_proj),('up',l.mlp.up_proj),('m',l.mlp.down_proj)]:
                hooks.append(mod.register_forward_hook(hook(k)))
            for off,chunk in enumerate(x.split(16)):
                z,u=s.tapped(l,chunk)
                o,g,v,m=[taps[k]for k in ['o','gate','up','m']]
                a=[chunk,o,chunk+o,g,v,u,m,z]
                stat.append(t.stack([w.square().sum(-1)for w in a],1))
                inds.append(t.stack([w[:,:3].abs().argmax(-1)for w in a],1))
                if off*16 in pick:
                    parts.append([w[0,:3].cpu().numpy() for w in [o,g,v,u,m]])
                chunk.copy_(z)
            for k in hooks:k.remove()
            del a,u,g,v,z,m,o,chunk,l,taps
        stats.append((t.cat(stat)*valid[:,None]).cpu().numpy());peaks.append(t.cat(inds).cpu().numpy())
        h.append(x[pick,:3].cpu().numpy())
        if j%3==1:s.log('layer '+str(j),3+2*j)
        if j==19:
            energy=np.stack(stats)
            np.save(s.out/'mid.npy',energy)
            np.savez(s.out/'mid-detail.npz',h=np.stack(h),**{k:np.stack([r[i]for r in parts]).reshape(20,6,3,-1)for i,k in enumerate(['o','gate','up','u','m'])})
    sc=s.score(x,last).cpu().numpy().reshape(5,32,2,11)
    err=float(np.max(abs(sc[0]-np.load(R/'qg2/base.npy')[:,0][:,[0,6]])))
    assert err<.001,err
    en=np.stack(stats)
    assert np.isfinite(en).all()
    np.savez(s.out/'full.npz',energy=en,peaks=np.stack(peaks),scores=sc,h=np.stack(h),err=err)
    np.savez(s.out/'components.npz',**{k:np.stack([r[i]for r in parts]).reshape(40,6,3,-1)for i,k in enumerate(['o','gate','up','u','m'])})
if __name__=='__main__':start(run)
