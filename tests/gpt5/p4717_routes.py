"""Post hoc diagnostics. Raw Q,K,V units are not comparable gains."""
from p4717_score import *
def main(tag):
    path=verify(tag)
    table=[]
    for j in range(2):
        a=dict(np.load(path/f'frame{j}.npz'))
        for u in range(3):
            f,v,q,h=[dc(response(a[k])[:,:,u])for k in ('full','V','QK','half')]
            # Check full-vector linear recombination and the identity for squared-error scores.
            err=f-v-q
            assert abs(sq(f)[0]-energy(response(a['full'])[:,:,u])[0])<1.e-8
            ratio=lambda x:float(np.linalg.norm(x)/np.linalg.norm(f))
            r=a['norms'][:,:,u,:,0].astype(float)
            norm=np.linalg.norm(r,axis=(0,2))
            y=response(a['full'])[:,:,u];m=response(a['common'])[:,:,u,None]
            beta=(y*m).sum(-1,keepdims=True)/np.maximum(1.e-18,(m*m).sum(-1,keepdims=True))
            assert np.max(np.abs(((y-beta*m)*m).sum(-1)))<1.e-8
            frac=ci(sq(y-beta*m)/sq(y-m))
            table.append(dict(frame=j,bank=u,rawRouteNormKVQ=norm.tolist(),Vrelative=ratio(v),QKrelative=ratio(q),VQKcos=cosine(v,q),nonadditiveNorm=ratio(err),halfError=ratio(f-2*h),residualBeyondGain=frac))
    print(tag,table[-1])
    write(R/f'{tag}_routes.json',table)
if __name__=='__main__':
    check_write(R,1<<22)
    for tag in MODELS:main(tag)
