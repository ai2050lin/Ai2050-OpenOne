"""Forecast group midpoint and signed half-change, then transport the previous panel's response shape."""
from p4709_transfer import grid,curve
from p4709_predict import fit,lock
from p4710_panel import *
def training(tag):
    return center(np.load(prev09/tag[0]/'anchors.npz')['y'][0])
def split(y):return (y[::2]+y[1::2])/2,(y[::2]-y[1::2])/2
def join(c,d):return np.stack([c+d,c-d],1).reshape(-1,11)
def predict(x,k,tag,folder):
    import torch as t
    def unit(a):return t.nn.functional.normalize(a,dim=-1)
    def kernel(a,n=192):
        h=unit(a).transpose(0,1)
        return (h[:,:n]@h.transpose(1,2)).mean(0).cpu().numpy().astype(float)
    y=training(tag);c,d=split(y)
    a=x[::2,-25:-23];b=x[::2,-17:-15]
    diff=kernel(a-b);bag=kernel(a+b)
    ctx=kernel(x[:,-14:],384)
    plain=(ctx+kernel(x[:,[-33,-32,-25,-24,-17,-16]],384))/2
    avg=kernel(x[::2,-10:]+x[1::2,-10:])
    end=kernel(x[::2,-10:]-x[1::2,-10:])
    tail=kernel(x[::2,-1:]-x[1::2,-1:])
    # Signed lexical match to both tag positions; no role index or correct target.
    w=unit(x[:,-11]);o=(unit(x[:,-29])-unit(x[:,-21]))
    match=(w*o).sum(-1)
    m=((match[::2]-match[1::2])/2).cpu().numpy().astype(float)
    sign=m[:192,None]*m[None,:]
    C=(bag+avg+kernel(x[::2,-25:-23])+kernel(x[::2,-17:-15]))*.25
    D=.35*end+.15*tail+.5*diff*sign
    np.savez(folder/f'kernels{k}.npz',C=C,D=D,plain=plain,diff=diff,m=m,end=end,tail=tail)
    def odd(h):return h[:,192:].T@np.linalg.solve(h[:,:192]+.05*np.eye(192),d)
    cm=fit(C,c)
    return {'pair'+str(k):join(cm,odd(D)),'plain'+str(k):fit(plain,y),
            'lex'+str(k):join(cm,odd(diff*sign)),'tail'+str(k):join(cm,odd((end+tail)/2))}
def shapes(tag):
    # Use only previous objects and their nine anchors, not P4710 answers.
    y=center(np.load(prev09/tag[0]/'anchors.npz')['y'])
    J=curve(anchor);d=y[-1]-y[0];groups=np.arange(384)//2%4
    keys=[];params=[]
    for j in range(5):
        sel=(groups==j)if j<4 else np.ones(384,bool)
        slope=((y[:,sel]-y[0,sel])*d[sel]).sum((1,2))/(d[sel]**2).sum()
        ix=int(((J-slope)**2).sum(1).argmin())
        keys.append(ix);params.append(grid[ix])
    return curve(doses)[keys].T,params
def project(base,profiles):
    n=len(base);p=np.arange(n);opp=p^1
    # item's first clause still names a third object.
    ix=2*(p%16>=8).astype(int)+p//2%2
    weights={'common':profiles[:,4:5],'type':profiles[:,ix],
             'linear':np.array(doses).mean(1)[:,None],'flat':np.zeros((len(doses),1))}
    return {k:base+g[:,:,None]*(base[opp]-base)for k,g in weights.items()}
