"""Numerical cross-check using all 105 pairwise margins, direct four-cell sums, gradient-free."""
from p4727_score import *
def audit(tag):
    d=R/tag
    a=read(d/'audit.json');assert max(a.values())<.01
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    result=read(d/'score.json')
    st=np.load(d/'stages.npy')[-1].astype(float)
    l,r=np.triu_indices(15,1)
    errs=[]
    def direct(x):
        y=x.reshape(len(x),250,2,2,2,17)[...,words]
        v=(y[1::2]-y[2::2])/2
        return ((v[...,l]-v[...,r])**2).sum(-1)/15
    energy=direct(st[:41]);joint=np.load(d/'joint.npy').astype(float)
    by=np.stack([direct(j)for j in joint])
    tables={}
    for group,sl in [('old',slice(122)),('fresh',slice(122,None))]:
        for f,key in enumerate(['latin','alias']):
            vals=result[group][key]
            e=energy[:,sl,f].sum((1,2))
            m=2*e[1::2]/(e[1::2]+e[::2])-1
            dd=m[:,1]-m[:,0]
            errs.append(abs(dd-np.array(vals['effects'])[:,0]).max())
            errs.append(abs(dd[0]-dd[1]-vals['test'][0][0]))
            e=by[:,:,sl,f].sum((2,3))
            m=2*e[:,1::2]/(e[:,1::2]+e[:,::2])-1
            z=m[:,:,1]-m[:,:,0]
            for var,y in [('S',z[:,0]),('T',z[:,0]-z[:,1])]:
                phi=[sum((y[i]-y[i|b])*(1/3 if i in [0,7-b]else 1/6)for i in range(8)if not i&b) for b in [1,2,4]]
                errs.append(abs(np.array(phi)-np.array(vals['dynamics'][var]['shap'])[:,0]).max())
            # Diagnostics: total energy ratio invariant under rotation in the linear limit.
            trace=energy[:,sl,f].sum((1,2)).reshape(10,2,2).sum(1)
            tables[group+'_'+key]=dict(ratios=trace[:,1]/trace[:,0],rotationTraceError=trace[[2,3,4,5]]/trace[[0,1,0,1]]-1)
    err=max(errs)
    assert err<1e-7,err
    write(d/'readback.json',summarize(dict(error=err,diagnostics=tables)))
    print(tag,err,read(d/'audit.json'))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
