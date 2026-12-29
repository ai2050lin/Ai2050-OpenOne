"""Supplementary orthogonal decomposition. A 15-token energy conflates task selection with within-task discrimination."""
from p4726_score import *
def axes(tag):
    d=R/tag;st=np.load(d/'stages.npy').astype(float)
    levels={f'L{i}':x[0] for i,x in enumerate(st)}
    levels.update(dict(np.load(d/'clamps.npz')))
    result={}
    for name,yy in levels.items():
        groups_out={}
        for j,source in ([(1,'season'),(5,'flower')]if name.startswith('L')else [(1,'season')]):
            y=response(yy.astype(float),words,j)
            c=y[...,:11];b=y[...,11:];means=c.mean(-1)-b.mean(-1)
            a1=energy(center(c));a2=energy(center(b))
            a3=energy(means[...,None]*np.sqrt(44/15))
            all_energy=energy(y)
            assert np.allclose(a1+a2+a3,all_energy,rtol=1e-10)
            for group,sel in groups.items():
                for a,form in enumerate(['latin','alias']):
                    vv=np.stack([v[sel,a]for v in [a1,a2,a3]],1)
                    # share of each term in g; all use one denominator per question
                    def credit(w):
                        return np.diff((w[...,1]-w[...,0])/w.sum((-1,-3))[...,None,:],axis=-1)[...,0]
                    scores=vv.sum(0)
                    v=credit(scores)
                    assert abs(v.sum()-contrast(scores.sum(0)))<1e-9
                    m=all_energy[sel,a]
                    def per_pair(m):return contrast(m)
                    z=per_pair(m)
                    entry=dict(credit=v,share=scores.sum(2)/scores.sum((0,2)),withinOnly=contrast(scores[:2].sum(0)),meanPair=z.mean(),maxShare=(m/m.sum(0)).max(),leaveOut=[contrast(m.sum(0)-m).min(),contrast(m.sum(0)-m).max()])
                    if name=='L3':
                        w=weights(len(sel))
                        bootstrap=(w@vv.reshape(len(sel),-1)).reshape(-1,3,2,2)
                        entry.update(creditCI=bounds(v,credit(bootstrap),9),equalCI=bounds(z.mean(),w@z/len(sel),3),withinCI=bounds(entry['withinOnly'],contrast(bootstrap[:,:2].sum(1)),3))
                    groups_out[group+'_'+form+'_'+source]=entry
        result[name]=groups_out
    print(tag,'credits',serialize(result['L3']['within_latin_season']))
    write(d/'axes.json',serialize(result))
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:axes(t)

