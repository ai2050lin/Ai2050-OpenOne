"""Descriptive paired context contrasts. Recompute both denominators at each family draw."""
from p4583_causal import *
def contrasts():
    pl=jsonread(PA)['plants'];n=len(pl)
    scores=np.load(CA/'score.npy').astype(float)
    e=np.var(scores-scores[:,9:10],-1).reshape(n,2,2,11)
    f,inv=np.unique([a['family']for a in pl],return_inverse=True);m=len(f)
    widths=np.array([list(map(len,a['token']))for a in pl])
    ok=(widths==widths[np.arange(n)^1])[:,::-1]
    mult=np.random.default_rng(4583).multinomial(m,[1/m]*m,10000)
    def reduction(x,mask):
        a=np.zeros((m,2))
        np.add.at(a,inv,np.stack([(x*mask).sum((1,2)),(e[...,0]*mask).sum((1,2))],1))
        r=np.concatenate([a.sum(0,keepdims=True),mult@a])
        return r[:,0]/r[:,1]
    def contrast(z):
        return dict(value=float(z[0]),ci=np.quantile(z[1:],[.025,.975]).tolist())
    summary={}
    for key,x in [('own',e[...,0]-e[...,1]),('alias',e[...,0]-e[...,2]),('wrong',e[...,0]-e[...,3]),('diff',e[...,3]-e[...,2])]:
        a,b0=[reduction(x,ok[:,:,None]*(np.arange(2)==i)) for i in [0,1]]
        c,d=[reduction(x,(ok.all(1)[:,None,None]&(np.arange(2)==i)[None,:,None]))for i in [0,1]]
        summary[key]={'flowerMinusLeaf':contrast(a-b0),'latinMinusCommonShared':contrast(c-d),'latin':contrast(c),'common':contrast(d)}
    save(R83/'paired.json',summary)
    print(summary)
if __name__=='__main__':contrasts()
