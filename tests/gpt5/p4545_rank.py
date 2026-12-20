from p4545_base import *
from p4545_discover import SPEC
def run(d,store):
    z=np.load(D/'discover/local/dev.npz');ids,w=dev()
    require(np.array_equal(z['ids'],ids) and np.array_equal(z['w'],w),'dev')
    v=z['heads'].astype(float);m=z['units'];y=v[...,0];energy=y.sum((1,2))
    require((energy>0).all(),'directions')
    score=(y*(w/energy)[:,None,None]).sum(0)
    require(abs(score.sum()-1)<1.e-6,'projection')
    amp=(v[...,1]*w[:,None,None]).sum(0)
    order=np.argsort(-score.ravel(),kind='stable')
    def choose(v,n):return np.argsort(-v,kind='stable')[:n]
    chosen=np.zeros((5,8,40),bool);rng=np.random.default_rng(4545)
    units=[];ur=[];heads=[]
    for i,n in enumerate([1,8,32]):chosen[i].flat[order[:n]]=True
    for i in range(8):
        n=int(chosen[2,i].sum())
        chosen[3,i,rng.choice(np.flatnonzero(~chosen[2,i]),n,False)]=True
        chosen[4,i,choose(amp[i],n)]=True
        a,b=m[i];top=choose(a,256)
        units.append([top,rng.choice(np.setdiff1d(np.arange(17408),top),256,False),choose(b,256)])
        for j,u in enumerate(top):ur.append(dict(layer=i+4,unit=u,rank=j+1,signed=a[u],amp=b[u]))
    for i,q in enumerate(order):
        l,h=divmod(q,40)
        heads.append(dict(rank=i+1,layer=l+4,head=h,kv=h//5,signed=score[l,h],power=amp[l,h],random=int(chosen[3,l,h]),active=int(chosen[4,l,h])))
    require(chosen.sum((1,2)).tolist()==[1,8,32,32,32],'size')
    pack(d,'fixed.npz',dict(head=chosen,units=np.array(units),score=score,amp=amp),store)
    check41(d,'heads.csv',heads,store);check41(d,'units.csv',ur,store)
    print([(r['layer'],r['head'],round(r['signed'],4)) for r in heads[:8]],chosen[2].sum(1),score[chosen[2]].sum())
if __name__=='__main__':
    calc(protocol('rank',dict(SPEC,cuda=False),['discover','rank'],['discover']),run)
