"""Post hoc nonidentifiability check. Same X is generated from an incompatible decomposition.
Replace the training companions by all other same-prompt and same-name-form training objects.
Measure the mismatch against the original held-out target after combining the two outputs."""
from p4748_score import *
def test(k):
    d=R/k
    w=np.load(prior/k/'energy.npz')['changes'][::2]
    m,e,c,i,z=np.load(d/'pred.npy',mmap_mode='r')
    truth=np.stack([others(v)for v in w])
    rows=read(prev/(k+'.json'))['rows'][:N];frames=strata(rows)
    h=np.load(prev/k/'early.npz');emb=h['h0'][0,:N];u=h['h8'][:,:N]
    co=np.empty_like(w);ind=np.empty_like(w);base=np.empty_like(w)
    fold=np.arange(N)//8%4
    for frame in sorted(set(frames)):
        for f in range(4):
            tr,te=[np.flatnonzero((frames==frame)&v)for v in (fold!=f,fold==f)]
            if not len(te):continue
            a=kernel(tr,te,[(v,v)for v in (emb,u[0],u[2])])[:len(te)]
            for j,layer in enumerate(w):
                y=layer[tr];mu=y.mean(0)
                # Mean over all possible training companions of this form.
                r=y.reshape(-1,2,y.shape[-1]);n=len(r)
                alt=((r.sum(0,keepdims=True)-r)/(n-1)).reshape(y.shape)
                co[j,te]=a@(alt-mu)+mu
                ind[j,te]=a@(y-alt)
                base[j,te]=r.mean(0)[te%2]
    # Independent post-hoc diagnostic using name form as metadata for a control.
    x=c+i
    err=float(np.abs(x-(co+ind)).max())
    assert err<.01,err
    losses=dict(raw=sq(w-x),new=sq(w-(co+ind)),change=sq(c-co),power=sq(c-m),base0=sq(truth-m),form=sq(truth-base),orig=sq(truth-c),alt=sq(truth-co),
        indiv=sq(w-truth),origI=sq(w-truth-i),altI=sq(w-truth-ind))
    def sub(mask):
        a={p:v[mask].sum()for p,v in losses.items()}
        return dict(componentChange=np.sqrt(a['change']/a['power']),rawRatio=a['new']/a['raw'],
              common=[1-a[l]/a['base0']for l in ('form','orig','alt')],individual=[1-a[l]/a['indiv']for l in ('origI','altI')])
    plant=np.array([r['domain']=='plant'for r in rows])
    out=dict(all=sub(np.ones(N,bool)),plant=sub(plant),daily=sub(~plant),diff=err)
    write(R/(k+'_reference.json'),out);print(k,out,flush=True)
if __name__=='__main__':
    for k in MODELS:test(k)
