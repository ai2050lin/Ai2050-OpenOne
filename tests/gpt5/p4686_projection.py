"""Post hoc check: projected wrong-object directions include the negative recipient residual."""
from p4686_metrics import *
def examine(tag):
    root=B/tag[0]
    rows=read(B/f'{tag}_test.json')
    keep=np.array([r['source']!=r['goal']for r in rows])
    out={}
    for k in levels:
        x=np.load(root/f'h{k}.npy').astype(float)-np.load(root/'h0.npy').astype(float)
        n=x[np.arange(len(x))^1]-x
        c=np.tile(np.load(B/(tag[0]+'t')/f'common{k}.npy'),(48,1,1))
        d=n-c
        def inner(u,v):return (u*v).sum(-1,keepdims=True)
        def proj(u):return u-n*inner(u,n)/inner(n,n)
        def unit(u):return u/np.sqrt(inner(u,u)).clip(min=1e-16)
        a=proj(-d)
        assert abs(proj(c)-a).max()<1e-7
        cos=[]
        for j in (8,-8):
            b=proj(np.roll(d,-j,axis=0))
            v=proj(np.roll(n,-j,axis=0))
            assert abs(v-a-b).max()<1e-7
            cos.append(inner(unit(v),unit(a))[...,0])
        values=np.stack(cos).mean(0)
        out[k]=dict(mean=interval(values[keep]),perSlot=values[keep].mean(0).tolist(),
                    positive=float((values[keep]>0).mean()))
    print(tag,out[14])
    write(B/f'{tag}_projection.json',out)
if __name__=='__main__':
    for tag in models:examine(tag)
