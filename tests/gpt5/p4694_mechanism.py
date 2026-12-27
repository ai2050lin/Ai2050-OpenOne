"""Compare four-cell signed contrasts and distinguish intervened continuations from interim readouts."""
from p4694_score import *
def ratio(a,b,g):
    rng=np.random.default_rng(4690)
    u,v=np.bincount(g,weights=a),np.bincount(g,weights=b)
    sample=rng.integers(len(u),size=(4000,len(u)))
    low,high=np.quantile(u[sample].sum(1)/v[sample].sum(1),[.025,.975])
    return [float(u.sum()/v.sum()),low,high]
def compare(x,ref,g):
    scale=dot(ref,ref)
    return dict(cos=ci(cosine(x,ref),g),projection=ratio(dot(x,ref),scale,g),
        power=ratio(dot(x,x),scale,g),recovery=ratio(scale-dot(x-ref,x-ref),scale,g),
        abs=ci(abs(margins(x)).mean(1),g))
def process(tag):
    doc,z,p,raw=load(tag)
    n=len(doc['rows'])
    idx=cells(n//4)
    g=np.arange(len(idx))//12
    c=contrast(center(z['dynamic']),idx)
    first=(np.arange(len(c))%12)<6
    ref=c[first]
    f=g[first]
    own,cross,near=[contrast(center(z[k]),np.arange(len(ref)*4).reshape(-1,4))for k in ['own','cross','near']]
    fixed=contrast(center(z['fixed']),cells(n//8))
    sensitivity=(own+cross)/2
    direction=(own-cross)/2
    assert np.allclose(sensitivity+direction,own)
    amp=dot(sensitivity,sensitivity)+dot(direction,direction)
    res=dict(shareSensitivity=ratio(dot(sensitivity,sensitivity),amp,f),
      powerDiff=ratio(dot(sensitivity,sensitivity)-dot(direction,direction),amp,f),
      projectionDiff=ratio(dot(sensitivity-direction,ref),dot(ref,ref),f),
      nearDiff=ratio(dot(own-near,ref),dot(ref,ref),f),
      alignment=ci(cosine(sensitivity,direction),f))
    for key,x in dict(fixed=fixed,own=own,cross=cross,near=near,sensitivity=sensitivity,direction=direction).items():
        res[key]=compare(x,ref,f)
    def describe(vals):
        return {k:compare(vals[flag],c[flag],g[flag]) for k,flag in [('all',g>=0),('first',first),('second',~first)]}
    for k in ['cut19','cut25','cut31','cut35']:
        res[k]=describe(contrast(center(z[k]),idx))
    previous=np.zeros_like(c)
    records=[]
    for k in range(26):
        att,post=[contrast(center(stage),idx) for stage in raw['lens'][k]]
        scale=dot(c,c)
        state=raw['state'][k]
        row=dict(layer=k+14,norm=state.mean(1).tolist(),directionCos=float(raw['trace'][k,:,2].mean()),
            att=ratio(dot(att-previous,c),scale,g),mlp=ratio(dot(post-att,c),scale,g),
            post=compare(post,c,g))
        records.append(row)
        previous=post
    assert np.allclose(c,previous)
    assert abs(sum(r['att'][0]+r['mlp'][0]for r in records)-1)<1e-7
    res['layers']=records
    res['bands']=[]
    for l,h in [(14,19),(20,25),(26,31),(32,35),(36,39)]:
        # Readout projection changes: not intervention-based mediation.
        diffs=[]
        for k in range(l,h+1):
            pre=np.zeros_like(c) if k==14 else contrast(center(raw['lens'][k-15,1]),idx)
            att,post=[contrast(center(t),idx) for t in raw['lens'][k-14]]
            diffs.append([att-pre,post-att])
        a,m=np.sum(diffs,axis=0)
        res['bands'].append(dict(span=[l,h],attention=ratio(dot(a,c),scale,g),mlp=ratio(dot(m,c),scale,g),total=ratio(dot(a+m,c),scale,g)))
    group=next(h for h,t in enumerate(doc['rows'])if t['word']=='mud')//8
    start=group*8
    case=dict(rows=doc['rows'][start:start+4],edges=doc['edges'][24*group:24*group+12],group=group,
              base=center(z['base'])[start:start+4].tolist(),pred=p['joint'][24*group:24*group+12].tolist())
    for key in ['cut19','cut25','cut31','cut35','dynamic']:case[key]=center(z[key])[24*group:24*group+12].tolist()
    case['firstContrast']={k:v[group*6].tolist()for k,v in dict(own=own,cross=cross,near=near,sensitivity=sensitivity,direction=direction,fixed=fixed,dynamic=ref).items()}
    res['case']=case
    write(B/f'{tag}_mechanism.json',res)
    print(tag,'response share',res['shareSensitivity'],'projection diff',res['projectionDiff'],'near',res['nearDiff'])
    for k in ['fixed','own','cross','near','direction','sensitivity']:print(k,np.round(res[k]['projection'],4),np.round(res[k]['cos'],4))
    for k in ['cut19','cut25','cut31','cut35']:print(k,np.round(res[k]['all']['recovery'],4))
    for v in res['bands']:print(v['span'],np.round([v['attention'][0],v['mlp'][0],v['total'][0]],4))
if __name__=='__main__':process(sys.argv[1])
