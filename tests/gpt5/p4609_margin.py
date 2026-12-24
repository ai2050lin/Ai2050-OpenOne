"""Descriptive initial headroom and post-edit changes, no causal eligibility changes."""
from p4609_score import *
def report(tag,g,a):
    data=read(R/(tag+'.json'))
    zero=np.load(R/g/'base.npy')[:,0].astype(float)
    after=np.load(R/a/'edit.npz')['after'][:,0].astype(float)
    x={name:[] for name in ('neighbor','leaf','same','newframe','true','false')}
    for i,pair in enumerate(data['pairs']):
        z=pair['new']
        def m(s):return s[:,z]-np.delete(s,z,axis=1).max(-1)
        for j in range(2):
            b=zero[i];y=after[i,j];n=f[1-j];t=f[j]
            for lab,ids in dict(neighbor=n,leaf=leaf,same=[n[0]],newframe=n[1:3],true=t[3:],false=n[3:]).items():
                for u in ids:x[lab].append([-m(b)[u],m(y)[u]-m(b)[u],int(y[u].argmax()!=b[u].argmax()),int(y[u].argmax()==z)])
    out={}
    for key,items in x.items():
        w=np.array(items)
        out[key]=dict(n=len(w),gap_median=float(np.median(w[:,0])),delta=avg(w[:,1]),absolute=avg(abs(w[:,1])),flips=int(w[:,2].sum()),wins=int(w[:,3].sum()),exceed2=int((w[:,1]>2).sum()))
    return out
if __name__=='__main__':
    check_write(R,1048576)
    write(R/'margins.json',{tag:report(tag,g,a) for tag,g,a in [('glm','gg1','ga1'),('qwen','qg2','qa1')]})
