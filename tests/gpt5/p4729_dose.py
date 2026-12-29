"""Post-primary sensitivity analysis, including even response and the physical baseline."""
from p4729_score import *
def dose(tag):
    d=R/tag;keys=read(d/'arms.json')
    z=np.load(d/'trace.npy')[-1].astype(float)
    def log(k):return center(z[keys.index(k)][:,words].reshape(N,4,2,2,15))
    def run(j,t):
        m=log('m'+str(j))
        return np.stack([log(f'{j}{i}{k}'+t+s)-m for i in range(2) for k in range(4) for s in '+-'],axis=-2).reshape(N,4,2,2,8,2,15)
    def odd(z):return (z[...,0,:]-z[...,1,:])*.5
    def even(z):return (z[...,0,:]+z[...,1,:])*.5
    y,h=[np.stack([run(j,t) for j in range(2)],-1).swapaxes(-1,-3).swapaxes(-1,-2) for t in ['full','half']]
    # [groups,plant,form,question,axis,mid,sign,word]
    full,proj,rem=[run(0,k) for k in ('full','proj','rest')]
    f,e,r=map(odd,(full,proj,rem))
    zero=log('m0');diff=log('m1')-zero
    def power(v,w):return np.sqrt(ratio(ss(v),ss(w))).tolist()
    out=dict(half_full=power(odd(h),odd(y)),nonlinear=power(odd(y)-2*odd(h),odd(y)),
             even_ratio=power(even(y),odd(y)),even_error=power(even(y)-4*even(h),even(y)),
             change_base=power(diff,zero),change_all=power(np.broadcast_to(diff[...,None,:],f.shape),f),
             rec_both=rec(full,proj),sum_error=power(f-e-r,f),netR=ratio((r*f).reshape(N,-1).sum(1),ss(f)))
    write(d/'dose.json',out)
    print(tag,{k:round(v[0],5) for k,v in out.items()})
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:dose(tag)
