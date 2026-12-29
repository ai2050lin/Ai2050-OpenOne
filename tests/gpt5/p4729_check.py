"""Independent recomputation using pairwise margins rather than centering. Supplemental decomposition."""
from p4729_score import *
def margin(x,indices):
    a,b=np.triu_indices(len(indices),1)
    v=x[...,indices]
    return v[...,a]-v[...,b]
def verify(tag):
    d=R/tag;keys=read(d/'arms.json')
    tr=np.load(d/'trace.npy',mmap_mode='r')
    assert len(keys)==149 and len(set(keys))==149 and tr.shape==(4,149,1808,17)
    src=np.load(d/'source.npz')
    x,E,sham=map(src.__getitem__,['X','E','sham'])
    W=np.load(R/f'{tag}_W.npz')['W']
    errors=[abs(x@W-src['Y']).max(),abs(E@W-src['Y']).max(),abs((x*sham).sum(-1)-(E*E).sum(-1)).max()]
    def contrast(name,stage=-1):
        def y(sgn):
            return np.array([tr[stage,keys.index(f'0{i}{k}'+name+sgn)]for i in range(2)for k in range(4)],float).transpose(1,0,2).reshape(N,4,2,2,8,17)
        return (y('+')-y('-'))*.5
    a=read(d/'stats.json')
    def test(x,y):
        return 1-float(((x-y)**2).sum()/(x*x).sum())
    tracks=[]
    for j in range(4):
        c=contrast('full',j)
        e=contrast('proj',j)
        r=contrast('rest',j)
        b=center(c[...,words])
        p=center(e[...,words])
        rest=center(r[...,words])
        def inter(x):return x[...,:11].mean(-1)-x[...,13:].mean(-1)
        tracks.append(dict(stage=j,E=test(b,p),R=test(b,rest),sum=test(b,p+rest),
            between=test(inter(c),inter(e)),color=test(center(c[...,:11]),center(e[...,:11])),
            cosine=float((b*p).sum()/np.sqrt((b*b).sum()*(p*p).sum())),
            projection=float((b*p).sum()/(b*b).sum()),norm=float(np.linalg.norm(p)/np.linalg.norm(b))))
    for name in ['proj','rest','fake','left']:
        e=contrast(name)
        for sub,q,w in [('main',slice(None),words),('color',0,list(range(11))),('season',1,list(range(13,17)))]:
            x1=margin(c[:,:,:,q],w);x2=margin(e[:,:,:,q],w)
            errors.append(abs(test(x1,x2)-a['physical'][sub][name][0]))
    assert max(errors)<1e-8
    doc=read(R/f'{tag}.json')
    row=doc['rows'][0]
    raw={}
    for label in ['clean','m0','m1']+[p+m+s for p in ['002','012','102','112'] for m in (['full','half','proj','rest','fake','left'] if p[0]=='0' else ['full','half'])for s in '+-']:
        z=tr[-1,keys.index(label),0].astype(float)
        raw[label]=[float(z[10]),float(z[9]),float(z[10]-z[9])]
    def calc(l):return (raw[l+'+'][2]-raw[l+'-'][2])*.5
    sample=dict(input=row['text'],pos=len(row['ids'])-1,raw=raw,energy=float(src['alpha'][0,2,0]),L=float(src['L']),odd={i:calc('002'+i)for i in ['full','proj','rest','fake','left']})
    write(d/'check.json',dict(error=float(max(errors)),tracks=tracks,sample=sample))
    print(tag,max(errors),sample['odd'],flush=True)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:verify(tag)
