"""Natural trajectories and direct final-query access interventions with relative positions preserved."""
from p4671_base import *
from p4667_run import runner,s,t,ar,gpu,cpu,Cache
from p4668_run import last_score
import torch.nn.functional as F

class Replace:
    def __init__(self, memory, index, last, donor=None):
        self.memory,self.index,self.last,self.donor=memory,index,last,donor
    def update(self,k,v,*args,**kwargs):
        def result(bank,value,component):
            a=bank[self.index]
            a[ar(len(a)),:,self.last]=value[:,:,0]
            if self.donor is None:return a
            return t.cat((a,bank[self.donor[:,component]]),dim=2)
        return result(self.memory[0],k,0),result(self.memory[1],v,1)

def replay(block,x,mem,indices,enabled,donors=None):
    vals=x.reshape(-1,s.H)
    for start in range(0,len(vals),256):
        a=vals[start:start+256]
        stop=start+len(a)
        ids=indices[start:stop]
        p=last[ids]
        d=None if donors is None else donors[start:stop]
        keep=(ar(s.W)[None]<=p[:,None])&((role[ids]==0)|((role[ids]&enabled[start:stop,None])!=0))
        if d is not None:
            keep=t.cat((keep,role[d[:,0]]==1),1)
        cache=Replace(mem,ids,p,d)
        rot=tuple(z[0,s.W-1].expand(len(a),1,-1)for z in rotation)
        y=block(a[:,None],position_embeddings=rot,past_key_values=cache,
                attention_mask=keep[:,None,None,:],use_cache=False)
        a.copy_(y[:,0])

def capture(x,depth):
    name=(role==1)
    pool=s.pool(x,name)
    suffix=(role==4)|(role==2)
    features=t.stack([pool,x[ar(len(x)),end],s.pool(x,suffix),x[ar(len(x)),last]],1)
    np.save(s.out/f"h{depth}.npy",cpu(features))

def forward(block,x,collect):
    memory=[]
    for start in range(0,len(x),40):
        a=x[start:start+40]
        positions=ar(s.W)[None]+s.W-1-last[start:start+len(a),None]
        rot=tuple(z[0,positions]for z in rotation)
        cache=Cache()
        y=block(a,position_embeddings=rot,past_key_values=cache if collect else None,use_cache=False)
        if collect:memory.append(cache.full)
        a.copy_(y)
    return tuple(t.cat(z)for z in zip(*memory))

def forecast(rows,panel):
    # Use first screening question in other families only.
    screen=read(B/(s.tag+".json"))
    logits=np.load(B/(s.tag[0]+"s")/"scores.npy")
    gold={(r["i"],r["name"]):z for r,z in zip(screen,logits)if r["frame"]==0}
    ids=[k for k,r in enumerate(rows)if r["kind"]==0 and r["i"]<len(panel)]
    labels=[panel[rows[k]["i"]]for k in ids]
    y=gpu(np.stack([gold[rows[k]["i"],rows[k]["j"]]for k in ids]))
    y=y-y.mean(1,keepdim=True)
    results={"ids":np.array(ids)}
    for domain in ("flower","object"):
        keys=sorted({r["family"]for r in labels if r["domain"]==domain})
        folds=np.array([keys.index(r["family"])%5 if r["domain"]==domain else -1 for r in labels])
        results["fold_"+domain]=folds
    lex=t.zeros(len(ids),4096,device="cuda")
    for i,k in enumerate(ids):
        text="^"+labels[i]["names"][rows[k]["j"]].lower()+"$"
        grams=[(ord(a)*131+ord(b))%4096 for a,b in zip(text,text[1:])]
        lex[i,grams]=1
    for dep in [0,4,8]:
        h=gpu(np.load(s.out/f"h{dep}.npy")[ids])
        views={"mean"+str(dep):h[:,0],"last"+str(dep):h[:,1],"query"+str(dep):h[:,3]}
        if dep==0:views["lex"]=lex
        for label,v in views.items():
            out=t.zeros_like(y)
            meanout=t.zeros_like(y)
            for domain in ("flower","object"):
                fold=results["fold_"+domain]
                for n in range(5):
                    train=gpu(np.flatnonzero((fold>=0)&(fold!=n)))
                    test=gpu(np.flatnonzero(fold==n))
                    if not len(test):continue
                    mu=y[train].mean(0)
                    meanout[test]=mu
                    a=F.normalize(v-v[train].mean(0))
                    kernel=a[train]@a[train].T
                    kernel.diagonal().add_(1)
                    out[test]=(a[test]@a[train].T)@t.linalg.solve(kernel,y[train]-mu)+mu
            results[label]=cpu(out)
            results["mean"]=cpu(meanout)
    np.savez(s.out/"forecast.npz",**results)
    write(s.out/"prediction.json",dict(time=time.strftime("%F %T"),digest=sha(s.out/"forecast.npz")))

@t.no_grad()
def experiment():
    global last,role,end,rotation
    rows=read(B/(s.tag+"_trial.json"))
    donors=read(B/(s.tag+"_donors.json"))["arms"]
    s.init_scores()
    n=len(rows)
    x,last=runner.inputs([r["ids"]for r in rows])
    role=gpu([r["roles"]+[0]*(s.W-len(r["ids"]))for r in rows])
    end=(ar(s.W)[None]*(role==1)).max(1).values
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device="cpu").cuda()
    rotation=rope(x[:1],ar(s.W*2)[None])
    # Common last index for all rows keeps relative donor-name distances to the query intact.
    check=gpu(np.linspace(0,n-1,32,dtype=int))
    raw=x[check].clone()
    target,correct,wrong=gpu(donors).T
    assert t.equal(last[target]-end[target],last[correct]-end[correct])
    assert t.equal(last[target]-end[target],last[wrong]-end[wrong])
    assert t.equal(role[correct],role[wrong])
    crossed=t.stack([t.cat([correct,wrong,correct,wrong]),t.cat([correct,wrong,wrong,correct])],1)
    s.log("start "+str(n),1)
    trials={}
    drift=[]
    for k in range(40):
        if k in [0,4,8,14,20,28]:capture(x,k)
        if k==8:forecast(rows,read(B/"panel.json"))
        if k in [8,20]:
            a=x[ar(n),last]
            flags=ar(8)
            trials["access"+str(k)]=(a.repeat(8,1,1),ar(n).repeat(8),flags.repeat_interleave(n),None)
            trials["donor"+str(k)]=(a[target].repeat(4,1,1),target.repeat(4),t.full_like(target.repeat(4),6),crossed)
        with s.layers(k)as (block,):
            raw=s.block(block,raw)
            mem=forward(block,x,k>=8)
            if k>=8:
                for vals,indices,enabled,source in trials.values():
                    replay(block,vals,mem,indices,enabled,source)
                del mem
                diff=trials["access8"][0][7]-x[ar(n),last]
                drift.append(float(diff.norm(dim=1).div(x[ar(n),last].norm(dim=1)).max()))
        s.log("B"+str(k),2+int(95*(k+1)/40))
    natural=s.score(x,last)
    results={k:cpu(last_score(v[0]))for k,v in trials.items()}
    audit={"shift":float((natural[check]-s.score(raw,last[check])).abs().max()),"drift":max(drift)}
    for dep in ("8","20"):
        audit["replay"+dep]=float(np.max(abs(results["access"+dep][7]-cpu(natural))))
    write(s.out/"audit.json",audit)
    print(audit,flush=True)
    assert max(audit.values())<.005 and all(np.isfinite(a).all()for a in results.values())
    np.savez(s.out/"effects.npz",natural=cpu(natural),**results)

if __name__=="__main__":
    verify(B/"trial_seal.json")
    run(experiment)
