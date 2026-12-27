"""Readback checks for the frozen arm identities, kernel predictions and crossings."""
from p4673_metrics import *
import math


def check(tag):
    folder=B/tag[0]
    rows=read(B/(tag+"_test.json"))
    poses={}
    for i,r in enumerate(rows):
        f=r["f"]
        assert r["i"]==i//66 and r["j"]==(i//33)%2 and f==i%33
        assert len(r["ids"])-r["end"]==15
        if f<32:
            assert sorted(r["ids"])==sorted(rows[i-f+(f^1)]["ids"])
            assert r["ids"]==rows[i-f+(f^16)]["ids"]
        if i<33 and f in [1,2,4,8,16,32]:
            poses[f]=[j-15 for j,(x,y) in enumerate(zip(r["ids"][-15:],rows[0]["ids"][-15:])) if x!=y]
    train=B/(tag[0]+"t")
    y=np.load(train/"train.npy").astype(float)
    y=center(y)
    estimates={}
    doc,pred=load(tag)
    for k in ["h0","h4","h8","last"]:
        file="h8.npy" if k=="last" else k+".npy"
        x=np.load(train/file)[:,int(k=="last")].astype(float)
        z=np.load(folder/file)[:,int(k=="last")].astype(float)
        z-=x.mean(0)
        x-=x.mean(0)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        # Independent joint prediction by separate full ridge fits for every cell.
        mu=y.mean(0,keepdims=True)
        coeff=np.linalg.solve(x@x.T+np.eye(96),(y-mu).reshape(96,-1))
        estimate=(z@x.T@coeff).reshape(y.shape)+mu
        estimates[k]=float(abs(estimate-pred[k+"_joint"]).max())
    assert max(estimates.values())<.001
    truth=doc["natural"][:,:32]
    # Check anchored simultaneous interventions including symmetric reciprocal matches.
    indices=np.arange(num)
    assert ((indices^1)^2==indices^3).all()
    z=doc["natural"]
    a,b=np.array(edges)[:,:2].T
    err=[abs(doc[k]-z[:,j]).max() for k,j in [("c0",a),("f0",a),("restore",b)]]
    err.append(abs(doc["c7"][:,:8]-z[:,b[:8]]).max())
    assert max(err)<.005
    report=dict(positions=poses,forecasts=estimates,replay=list(map(float,err)))
    report["interaction"]={}
    for key in ["h8_add","h8_joint","last_joint"]:
        joint=pred[key]
        residual_true=residual(center(truth))
        delta=residual(joint)
        report["interaction"][key]=dict(slope=float((residual_true*delta).sum()/max(1e-8,(delta*delta).sum())),
            rms=energy(delta)**.5,truth=energy(residual_true)**.5)
    report["frames"]=[]
    for k in [0,1,2,4,8,16,32]:
        winners=z[:,k].argmax(1)
        label=outer if k!=1 else inner
        report["frames"].append([k,int(sum(winners==label)),int((winners.reshape(-1,2)==label.reshape(-1,2)).all(1).sum())])
    report["forecast"]=read(folder/"prediction.json")
    return report


if __name__=="__main__":
    old.verify(B/"locked.json")
    old.verify(B/"seal.json")
    for tag in sys.argv[1:]:
        summary=check(tag)
        print(tag,summary)
        write(B/(tag+"_audit.json"),summary)

