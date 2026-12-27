"""Keep the receiving name KV and final state. Intervene on preceding question slots."""
from p4673_train import Batch,runner,s,t,ar,gpu,cpu,Cache
from p4668_run import last_score
from p4674_panel import *
from torch.nn.functional import normalize
import psutil


class Questions(Batch):
    def __init__(self,split):
        self.rows=read(B/f"{s.tag}_{split}.json")
        self.x,self.last=runner.inputs([r["ids"] for r in self.rows])
        self.n=len(self.rows)
        self.index=ar(self.n)
        self.start=gpu([r["start"] for r in self.rows])
        self.end=gpu([r["end"] for r in self.rows])
        self.mask=(ar(s.W)[None]>=self.start[:,None])&(ar(s.W)[None]<self.end[:,None])
        self.pos=ar(s.W)[None]+s.W+4-self.last[:,None]
        rope=type(s.net.model.rotary_emb)(config=s.net.config,device="cpu").cuda()
        self.rot=rope(self.x[:1],ar(2*s.W+6)[None])
        self.focus=gpu([next(p for p,(a,b) in enumerate(zip(r["ids"],self.rows[j^1]["ids"])) if a!=b)
                        for j,r in enumerate(self.rows)])
        self.base=self.index[::6]

    def record(self,k):
        name=s.pool(self.x[self.base],self.mask[self.base])
        focus=self.x[self.index,self.focus]
        np.savez(s.out/f"h{k}.npz",name=cpu(name),focus=cpu(focus).reshape(-1,6,s.H))


def weights(x,y):
    x,y=gpu(x),gpu(y)
    avg=x.mean(0)
    x,y=normalize(x-avg),normalize(y-avg)
    kernel=x@x.T
    kernel.diagonal().add_(1)
    return (y@x.T)@t.linalg.inv(kernel)


def forecast():
    source=runner.verify(s.tag[0]+"t")
    d=np.load(source/"data.npz")
    natural=gpu(d["natural"])
    natural=natural-natural.mean(-1,keepdim=True)
    base=natural.mean(0)
    avg=base.mean(0)
    delta=gpu(d["delta_free"])-natural
    delta-=delta.mean(-1,keepdim=True)
    predictions={"mean":cpu(avg.expand(160,6,11)),"tail":cpu(base.expand(160,6,11)),
                 "causal_mean":cpu(delta.mean(0).expand(160,6,11))}
    for k in (0,4,8):
        key=f"h{k}"
        train,test=[np.load(folder/(key+".npz")) for folder in [source,s.out]]
        w=weights(train["name"],test["name"])
        name=w@(natural.mean(1)-avg)
        predictions[key+"_name"]=cpu((avg+name[:,None]).expand(-1,6,-1))
        predictions[key+"_add"]=cpu(base+name[:,None])
        for kind in ["joint","focus"]:
            out=[]
            effect=[]
            for j in range(6):
                coef=w if kind=="joint" else weights(train["focus"][:,j],test["focus"][:,j])
                out.append(base[j]+coef@(natural[:,j]-base[j]))
                effect.append(delta[:,j].mean(0)+coef@(delta[:,j]-delta[:,j].mean(0)))
            predictions[key+"_"+kind]=cpu(t.stack(out,1))
            predictions[key+"_"+kind+"_effect"]=cpu(t.stack(effect,1))
    assert all(np.isfinite(v).all() for v in predictions.values())
    np.savez(s.out/"forecast.npz",**predictions)
    write(s.out/"prediction.json",dict(at=time.strftime("%F %T"),sha=sha(s.out/"forecast.npz"),
                                       train=sha(source/"done.json")))


class Cross:
    def __init__(self,batch):
        self.d=batch
        self.i=batch.index
        self.alt=self.i^1
        self.states={}
        self.error=t.zeros(2,device="cuda")
        # each object spans 12 rows; successive pairs share a group
        same=self.i
        other=(self.i//12^1)*12+self.i%12
        distant=(self.i+batch.n//2)%batch.n
        alias=(self.i//6^1)*6+self.i%6
        self.sources={"own":same,"other":other,"far":distant,"alias":alias}
        self.slots=t.where((ar(s.W)[None]>=batch.end[:,None])&(ar(s.W)[None]<batch.last[:,None]))
        r,p=self.slots
        self.gathers={}
        for name,source in self.sources.items():
            assert t.equal(source[source],same)
            assert t.equal(batch.last[source]-batch.end[source],batch.last-batch.end)
            self.gathers[name]=(source[r],p+batch.end[source[r]]-batch.end[r])
        for arm in ["base","switch","same","both","delta","far_same","far_both","far_delta","alias_same","alias_both","alias_delta"]:
            for mode in ["hold","free"]:
                self.states[arm+"_"+mode]=batch.x[same,batch.last]
        self.states["restore"]=batch.x[self.alt,batch.last]

    def project(self,block,q,mem):
        d=self.d
        r,p=self.slots
        rot=tuple(v[0,s.W+4].expand(d.n,1,-1) for v in d.rot)
        allowed=ar(s.W)[None]<=d.last[:,None]
        for ix,c in enumerate(mem):
            diff=(c[self.alt]-c).abs().amax((1,3))
            self.error[ix]=t.maximum(self.error[ix],diff.masked_fill(~d.mask,0).max())
        def step(key,kv,query):
            x=self.states[key]
            if query is not None:
                hook=block.self_attn.q_proj.register_forward_hook(lambda m,a,y:q[query,None])
            try:
                x.copy_(block(x[:,None],position_embeddings=rot,past_key_values=Cache(kv,self.i,d.last),
                              attention_mask=allowed[:,None,None],use_cache=False)[:,0])
            finally:
                if query is not None:
                    hook.remove()
        for source,(j,u) in self.gathers.items():
            prefix={"other":"","far":"far_","alias":"alias_","own":""}[source]
            arms=["base","switch"] if source=="own" else ["same","both","delta"]
            for arm in arms:
                kv=[]
                for c in mem:
                    z=c.clone()
                    if arm=="delta":
                        z[r,:,p]+=c[j^1,:,u]-c[j,:,u]
                    elif arm!="base":
                        z[r,:,p]=c[j^1 if arm in ("switch","both") else j,:,u]
                    kv.append(z)
                step(prefix+arm+"_hold",kv,self.i)
                step(prefix+arm+"_free",kv,None)
                if arm=="switch":
                    step("restore",kv,self.alt)


@t.no_grad()
def execute():
    s.init_scores()
    split="train" if sys.argv[2].endswith("t") else "test"
    batch=Questions(split)
    s.log(split+" "+str(batch.n),1)
    rss=[]
    for k in range(40):
        if k in [0,4,8]:
            batch.record(k)
        if k==8:
            if split=="test":
                forecast()
                s.log("prediction sealed",20)
            cross=Cross(batch)
        with s.layers(k) as (block,):
            mem=batch.forward(block,k>=8)
            if k>=8:
                cross.project(block,*mem)
                del mem
            rss.append(psutil.Process().memory_info().peak_wset)
        s.log(f"B{k}",2+int(95*(k+1)/40))
    data={key:cpu(last_score(x)).reshape(-1,6,11) for key,x in cross.states.items()}
    data["natural"]=cpu(s.score(batch.x,batch.last)).reshape(-1,6,11)
    audit={key:float(np.abs(data[key]-data["natural"][:,np.arange(6)^(key=="restore")]).max())
           for key in ["base_hold","base_free","restore"]}
    audit.update(nameKV=cpu(cross.error).tolist(),peak_host=max(rss),trajectories=batch.n*len(cross.states))
    write(s.out/"audit.json",audit)
    print(audit)
    assert max(audit[k] for k in ("base_hold","base_free","restore"))<.005
    assert all(np.isfinite(z).all() for z in data.values())
    np.savez(s.out/"data.npz",**data)


if __name__=="__main__":
    runner.B=B
    old.verify(B/"seal.json")
    runner.start(execute)
