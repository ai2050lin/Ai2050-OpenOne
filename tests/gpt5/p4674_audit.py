"""CPU float64 refit and verification against previous fixed-object replay."""
from p4674_metrics import *

def ridge(x,y,z):
    m=x.astype(float).mean(0)
    def unit(v):
        w=v-m
        return w/np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-12)
    u,v=unit(x),unit(y)
    return v@u.T@np.linalg.solve(np.eye(len(x))+u@u.T,z-z.mean(0))+z.mean(0)


def audit(tag):
    full=loaded(tag)
    train=B/(tag[0]+"t")
    test=B/tag[0]
    with np.load(train/"data.npz") as a,np.load(prev/(tag[0]+"d2")/"direct.npz") as b:
        repeat={k:float(abs(a[k][:,:2]-b[k2]).max()) for k,k2 in
                [('natural','natural'),('switch_free','f2'),('switch_hold','c2')]}
        z=centered(a["natural"].astype(float))
        change=centered(a["delta_free"].astype(float))-z
    p=np.load(test/"forecast.npz")
    diff={}
    for k in [0,4,8]:
        key=f"h{k}"
        x,y=[np.load(d/(key+".npz")) for d in [train,test]]
        for kind,target in [("",z),("_effect",change)]:
            pred=np.stack([ridge(x["focus"][:,j],y["focus"][:,j],target[:,j]) for j in range(6)],axis=1)
            diff[key+kind]=float(abs(pred-p[key+"_focus"+kind]).max())
        pred=ridge(x["name"],y["name"],z.mean(1))[:,None]+z.mean(0)-z.mean((0,1))
        diff[key+"_add"]=float(abs(pred-p[key+"_add"]).max())
    for folder in [train,test]:
        audit=read(folder/"audit.json")
        assert max(audit["base_hold"],audit["base_free"],audit["restore"],*audit["nameKV"])<.005
    print(tag,repeat,diff)
    assert max(repeat.values())<.005 and max(diff.values())<.0001
    write(B/(tag+"_audit.json"),dict(replay=repeat,refit=diff))


if __name__=="__main__":
    for tag in models:
        audit(tag)
