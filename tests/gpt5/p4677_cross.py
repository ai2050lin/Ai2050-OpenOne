"""Single-site counterfactuals. Only the last position is recomputed thereafter."""
from p4677_run import *
from p4668_run import last_score
from torch.nn.functional import normalize


class Interventions:
    def __init__(self,batch):
        self.batch=batch
        source=runner.verify(s.tag[0]+"t")
        self.candidate=read(source/"candidate.json")
        self.groups=read(source/"groups.json")
        self.operations=np.load(source/"operations.npz")
        self.first=min(28,self.candidate["block"])
        self.n=batch.n
        self.idx=ar(self.n)
        self.frame=self.idx%12
        self.pair=(self.idx//12)*12+gpu([4,5,6,7,0,1,2,3,10,11,8,9])[self.frame]
        self.focus=(self.idx//12)*12+gpu([2,3,0,1,6,7,4,5,9,8,11,10])[self.frame]
        self.last=batch.last[:self.n]
        self.rot=tuple(v[0,self.last][:,None] for v in s.rot)
        self.allowed=ar(s.W)[None,:]<=self.last[:,None]
        self.arms={}
        self.journal={}
        self.site={}

    def advance(self,block,x,memory):
        output=[]
        for j in self.idx.split(320):
            cache=Cache(memory,j,self.last[j])
            h=block(x[j,None],position_embeddings=tuple(v[j] for v in self.rot),
                    attention_mask=self.allowed[j,None,None],past_key_values=cache,use_cache=False)
            output.append(h[:,0])
        return t.cat(output)

    def add(self,name,x):
        self.arms[name]=x

    def cancel(self,block,before,mid,after):
        attn=self.candidate["branch"]=="attn"
        h,u=(before,mid) if attn else (mid,after)
        direction=normalize(h-h[self.pair])
        coeff=((u-h)*direction).sum(1,keepdim=True).clamp(max=0)
        erased=direction*coeff
        noise=normalize(t.randn_like(h))*coeff
        self.site.update(contraction=cpu(coeff[:,0]),delta=cpu((h-h[self.pair]).norm(dim=1)),
                         result=cpu((u-u[self.pair]).norm(dim=1)))
        def finish(x):
            if not attn:
                return x
            return x+block.mlp(block.post_attention_layernorm(x))
        for name,change in [("block",erased),("random",noise),("reverse",-erased)]:
            self.add("cancel_"+name,finish(u-change))
        self.add("cancel_restore",finish(u-erased+erased))

    def neurons(self,block,after,z):
        group_rows={}
        for key,start,stop,width in [("cross",0,8,4),("direct",8,12,2)]:
            rows=self.idx[(self.frame>=start)&(self.frame<stop)]
            for kind,indices in self.groups[key].items():
                ix=gpu(indices)
                acts=z[rows[:,None],ix]
                diff=acts-acts.reshape(-1,width,len(ix)).mean(1).repeat_interleave(width,0)
                group_rows.setdefault(kind,t.zeros_like(after))[rows]=diff@block.mlp.down_proj.weight[:,ix].T
                if kind=="common":
                    group_rows.setdefault("single",t.zeros_like(after))[rows]=diff[:,:1]*block.mlp.down_proj.weight[:,ix[0]]
                self.site[key+"_"+kind]=cpu(acts)
        for kind,delta in group_rows.items():
            self.add("ko_"+kind,after-delta)
            self.site["norm_"+kind]=cpu(delta.norm(dim=1))
        erased=group_rows["common"]
        self.add("half",after-erased*.5)
        self.add("rescue",after-erased+erased)

    def perturb(self,block,h,memory):
        wording=(h[self.pair]-h)*.5
        radius=wording.norm(dim=1,keepdim=True)
        focus=normalize(h[self.focus]-h)*radius
        random=normalize(t.randn_like(h))*radius
        rows=self.batch.rows[:self.n]
        sign=gpu([1-2*r["focus"] for r in rows])[:,None]
        operation=t.where((self.frame<8)[:,None],gpu(self.operations["cross"]),gpu(self.operations["direct"]))*sign
        self.site["radius"]=cpu(radius[:,0])
        for key,change in [("word",wording),("focus",focus),("noise",random),
                           ("op",operation),("negative",-operation),("null",normalize(t.randn_like(h))*operation.norm(dim=1,keepdim=True))]:
            self.add(key,self.advance(block,h+change,memory))

    def step(self,k,block,before,mid,after,z,memory):
        before,mid,after,z=[a[:self.n] for a in (before,mid,after,z)]
        if k==self.first:
            self.add("replay",before)
        for key,x in self.arms.items():
            self.arms[key]=self.advance(block,x,memory)
        if k==self.candidate["block"]:
            self.cancel(block,before,mid,after)
        if k==28:
            self.perturb(block,before,memory)
            self.neurons(block,after,z)
        self.journal[str(k)]=len(self.arms)

    def finish(self,before):
        z=last_score(before[:self.n])
        out={k:cpu(last_score(x)) for k,x in self.arms.items()}
        err={k:float(abs(out[k]-cpu(z)).max()) for k in ("replay","cancel_restore","rescue")}
        write(s.out/"audit.json",dict(error=err,arms=self.journal,count=len(out)*self.n))
        print(err)
        assert max(err.values())<.005 and all(np.isfinite(v).all()for v in out.values())
        np.savez(s.out/"arms.npz",**out)
        np.savez(s.out/"site.npz",**self.site)


if __name__=="__main__":
    old.verify(B/"seal.json")
    runner.B=B
    files=[B/"seal.json",code/"p4677_cross.py"]
    for tag in models:
        src=runner.verify(tag[0]+"t")
        files.append(src/"done.json")
    assert not (B/"lock.json").exists()
    write(B/"lock.json",{str(f.relative_to(ROOT)):sha(f) for f in files})
