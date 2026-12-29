"""Signed agreement with the observed contrast is not gain in norm. Assess both plus angle change."""
from p4730_score import *
def main(tag):
    a=data(R/tag,'own')[0]
    g=genus[np.arange(N*4)//4]
    def contrast(fn):
        x,e,r=map(fn,a[:3])
        den=ss(x);b=ss(e)
        q=dot(x,e)/b
        loss=ss(x-q.reshape((len(x),)+(1,)*(x.ndim-1))*e)
        items=dict(net=(dot(x,r),den),e2=(b,den),r2=(ss(r),den),cross=(dot(e,r),den),
                   orth_err=(loss,den),linear=(ss(x-e-r),den),
                   strength_change=((den>b).astype(float),np.ones(len(x))),
                   er_negative=((dot(e,r)<0).astype(float),np.ones(len(x))))
        # Test the relative norm directly, on aggregate energies.
        res=stats(g,items)
        res['norm_ratio']=[v**(-.5) for v in np.array(res['e2'])[[0,2,1]]]
        return res
    out=dict(raw=contrast(lambda x:x),C=contrast(lambda x:(x[:,0]+x[:,1])/2),D=contrast(lambda x:(x[:,0]-x[:,1])/2))
    write(R/tag/'balance.json',out)
    for k,z in out.items():
        print(tag,k,*[np.round(z[x],4).tolist()for x in ('net','norm_ratio','cross','orth_err')])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:main(tag)
