"""Exploratory control: transport a common vector in hidden vs output space."""
from p4740_score import *
def interaction(tag):
    rows=read(R/(tag+'.json'))['rows'];f=np.array([r['frame']for r in rows]);n=len(f);alt=np.arange(n)^1
    d=R/tag;h=float(np.load(d/'rows_map.npz')['half'])
    l=dict(zip(read(d/'rows_arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
    s=(l['plus']-l['minus'])/(2*h)
    c=np.load(d/'calibration.npz')['truth'].reshape(32,16,-1)[:16].mean(0)
    def frame(x):return np.stack([x[f==j].mean(0)for j in range(16)])[f]
    def measure(x,delta):
        w=x[alt]-x
        a=w-frame(w)
        out={}
        for k,y in delta.items():
            b=y-frame(y)
            out[k]=dict(total=1-err(w,y).sum()/sq(w).sum(),variable=1-err(a,b).sum()/sq(a).sum(),
                    inner=(a*b).sum()/sq(a).sum(),strength=sq(b).sum()/sq(a).sum())
            out[k]['split']=[]
            for subset in [np.arange(n)<2560,np.arange(n)>=2560]:
                def rem(v):
                    return np.concatenate([v[j]-v[j].mean(0)for m in range(16)for j in [subset&(f==m)]])
                out[k]['split'].append(1-err(rem(w),rem(y)).sum()/sq(rem(w)).sum())
        return out
    s0={k:(l[k+'P']-l[k+'M'])/(2*h)-s for k in ('shared','back','rand')}
    d0={k:l[k]-l['D'] for k in s0}
    # Different object, same frame and format. Roll groups as a block by two object ids.
    assert (np.roll(f,16)==f).all()
    dc=c[f^1]-c[f]
    for x,b in [(s0,dc[:,3:14]),(d0,dc[:,14:25])]:
        x['constant']=b;x['shuffle']=np.roll(x['shared'],16,axis=0)
    y=dict(S=measure(s,s0),D=measure(l['D'],d0))
    write(R/(tag+'_interaction.json'),y)
    print(tag,[(k,round(z['total'],3),round(z['variable'],3))for k,z in y['S'].items()],y['S']['shared']['split'])
if __name__=='__main__':
    for t in sys.argv[1:]or list(MODELS):interaction(t)
