"""Post hoc. Locate transfer failures in amplitude, angular alignment or donor-specific responses."""
from p4716_score import *
def diagnostic(tag):
    path,d,v,p=testdata(tag)
    ww=p['h141'].astype(float)
    offset=[]
    for j in range(2):
        with np.load(path/f'test{j}.npz') as x:
            mat=x['offsets'].astype(float)
        mat=mat/np.linalg.norm(mat,axis=-1,keepdims=True)
        prod=mat@mat.transpose(0,2,1)
        ii,jj=np.triu_indices(4,1)
        offset.append(prod[:,ii,jj].mean(-1))
    out=dict(earlyWeightsRange=[float(ww.min()),float(ww.max())],
        effectiveDonors=float((1/(ww*ww).sum(-1)).mean()),operationCos=np.array(offset).tolist())
    for k in tasks:
        A=v[k];M=p[k][3]
        y=A[...,1,:];x=M[...,1,:]
        x0=x-x.mean(0);y0=y-y.mean(0)
        small=residual(A[...,0,:]);main=residual(y)
        r=np.linalg.norm(x0)/np.linalg.norm(y0)
        c=float((x0*y0).sum()/np.linalg.norm(x0)/np.linalg.norm(y0))
        out[k]=dict(energyRatio=float(r),alignment=c,consistency=ci(1-var(main-small)/var(main)),
            oracleR=float(max(c,0)**2),observedR=float(2*r*c-r*r),
            donorSpread=ci(np.sqrt(var(residual(x))/var(main))))
        check=read(R/f'{tag}_score.json')['forecast'][k][1]['methods']['h14'][0]
        assert abs(out[k]['observedR']-check)<1e-6
    print(tag,out['effectiveDonors'],out['earlyWeightsRange'])
    for k in tasks:print(k,[round(x,5)for x in (out[k]['alignment'],out[k]['energyRatio'],out[k]['consistency'][0],out[k]['donorSpread'][0])])
    write(R/f'{tag}_diagnostic.json',out)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:diagnostic(tag)
