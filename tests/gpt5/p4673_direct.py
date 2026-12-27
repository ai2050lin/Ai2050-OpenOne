"""Exploratory replay on the equal-length direct outside/inside contrast."""
from p4673_test import *
from p4673_metrics import interval,center,energy,save,outer,inner

class Direct(Batch):
    def __init__(self):
        self.rows=[r for r in read(B/(s.tag+"_order.json")) if r["f"] in (3,4)]
        self.x,self.last=runner.inputs([r["ids"] for r in self.rows])
        self.n=len(self.rows)
        assert self.n==192
        oldrows=read(B/f"{s.tag}_test.json")[::33]
        for i,row in enumerate(self.rows):
            prefix=oldrows[i//2]
            assert row["ids"][:prefix["end"]]==prefix["ids"][:prefix["end"]]
            assert len(row["ids"])-prefix["end"]==9
        self.start=gpu([r["start"] for r in oldrows]).repeat_interleave(2)
        self.end=gpu([r["end"] for r in oldrows]).repeat_interleave(2)
        self.length=self.end-self.start
        self.base=ar(96)*2
        self.pos=ar(s.W)[None]+s.W+4-self.last[:,None]
        rope=type(s.net.model.rotary_emb)(config=s.net.config,device="cpu").cuda()
        self.rot=rope(self.x[:1],ar(2*s.W+6)[None])


class Cross(Trial):
    def __init__(self,batch):
        self.batch=batch
        self.arms=[]
        self.locations=ar(int(batch.length.max()))
        self.err=t.zeros(2,device="cuda")
        a=ar(192).reshape(96,2)
        b=a^1
        for mask in range(8):
            self.add("c"+str(mask),a,b if mask&1 else a,b if mask&2 else a,b if mask&4 else a,a)
        for mask in range(4):
            self.add("f"+str(mask),a,b if mask&1 else a,b if mask&2 else a,None,a)
        for key,src in [("true",a^2),("wrong",a^6),("zero",a)]:
            self.add(key,a,a,a,None,a,key,src)
        self.values=[batch.x[args[1],batch.last[args[1]]] for _,_,args in self.arms]

    def project(self,block,q,mem):
        d=self.batch
        ix=ar(192)
        last=d.last
        rot=tuple(v[0,s.W+4].expand(192,1,-1) for v in d.rot)
        allowed=ar(s.W)[None]<=last[:,None]
        suffix=(ar(s.W)[None]>=d.end[:,None])&(ar(s.W)[None]<last[:,None])
        for (_,_,args),x in zip(self.arms,self.values):
            _,_,source,query,_,donor,mode=args
            k,v=[t.where(suffix[:,None,:,None],c[source],c) for c in mem]
            if mode!="base":
                r,p=t.where(self.locations[None]<d.length[:,None])
                slots=d.start[r]+p
                if mode=="zero":
                    v[r,:,slots]=0
                else:
                    src=donor[r]
                    j=((2*p+1)*d.length[src])//(2*d.length[r])
                    vector=mem[1][src,:,d.start[src]+j]
                    size=v[r,:,slots].norm(dim=-1,keepdim=True)
                    edited=normalize(vector,dim=-1)*size
                    self.err[0]=t.maximum(self.err[0],(edited.norm(dim=-1,keepdim=True)/size-1).abs().max())
                    v[r,:,slots]=edited
            cache=Cache((k,v),ix,last)
            if query is not None:
                hook=block.self_attn.q_proj.register_forward_hook(lambda m,a,y:q[query,None])
            try:
                x.copy_(block(x[:,None],position_embeddings=rot,past_key_values=cache,
                              attention_mask=allowed[:,None,None],use_cache=False)[:,0])
            finally:
                if query is not None:
                    hook.remove()


@t.no_grad()
def run_direct():
    s.init_scores()
    batch=Direct()
    s.log("direct 192 rows 2880 trajectories",1)
    for layer in range(40):
        if layer==8:
            cross=Cross(batch)
        with s.layers(layer) as (block,):
            memory=batch.forward(block,layer>=8)
            if layer>=8:
                cross.project(block,*memory)
                del memory
        s.log("B"+str(layer),2+int(95*(layer+1)/40))
    z=cpu(s.score(batch.x,batch.last)).reshape(96,2,11)
    data={key:cpu(last_score(x)).reshape(96,2,11) for (key,_,_),x in zip(cross.arms,cross.values)}
    path=B/(s.tag[0]+"o")
    rows=read(B/(s.tag+"_order.json"))
    old_scores=np.load(path/"order.npy")[[i for i,r in enumerate(rows) if r["f"] in (3,4)]].reshape(z.shape)
    errors=dict(repeat=float(abs(old_scores-z).max()),norm=float(cross.err[0]),
                control=float(abs(data["c0"]-z).max()),all=float(abs(data["c7"]-z[:,::-1]).max()))
    write(s.out/"audit.json",errors)
    print(errors,flush=True)
    assert max(errors.values())<.005 and errors["norm"]<1e-4
    np.savez(s.out/"direct.npz",natural=z,**data)


def summarize(tag):
    path=B/(tag[0]+"d2")
    assert sha(path/"direct.npz")==read(path/"done.json")["direct.npz"]
    data=dict(np.load(path/"direct.npz"))
    z=data.pop("natural")
    label=np.stack([outer,inner],1)
    good=(z.argmax(2)==label).all(1)&(outer!=inner)
    delta=center(z[:,::-1]-z)
    out=dict(n=int(good.sum()),rms=energy(delta)**.5)
    for key,v in data.items():
        err=center(v-z[:,::-1])
        rel=err-err.mean(0)
        out[key]=dict(R=1-energy(err)/energy(delta),relative=1-energy(rel)/energy(delta-delta.mean(0)),
                      opposite=int((v[good].argmax(2)==label[good,::-1]).sum()))
    err={}
    for key in ["true","wrong","zero"]:
        err[key]=(data[key][:,0]-z[:,0])[np.arange(11)!=outer[:,None]].reshape(96,10).std(1)
    out["gap"]=interval(err["wrong"]-err["true"])
    out["vsZero"]=interval(err["zero"]-err["true"])
    write(B/(tag+"_direct.json"),out)
    print(tag,{k:out[k] for k in ["n","rms","c1","c2","c4","c6","f1","f2","gap","vsZero"]})
    return good


if __name__=="__main__":
    if sys.argv[1]=="lock":
        old.verify(B/"order_seal.json")
        old.verify(B/"locked.json")
        paths=[B/"order_seal.json",B/"locked.json",code/"p4673_direct.py",code/"p4673_metrics.py"]
        for k in ["qo","go"]:
            paths.extend([B/k/"order.npy",B/k/"done.json"])
        assert not (B/"direct2_seal.json").exists()
        write(B/"direct2_seal.json",{str(f.relative_to(ROOT)):sha(f) for f in paths})
    elif sys.argv[1]=="score":
        passes=[summarize(tag) for tag in models]
        print("both",int(np.sum(passes[0]&passes[1])))
    else:
        old.verify(B/"direct2_seal.json")
        run(run_direct)

