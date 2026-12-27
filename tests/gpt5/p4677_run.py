"""Natural state traces, train-only branch and neuron selection."""
from p4677_panel import *
from p4667_run import runner,s,t,ar,gpu,cpu,Cache
import psutil

def grid(x):
    return x.reshape(-1,12,*x.shape[1:])

def contrasts(x):
    z=grid(x)
    a,b,c,d=z[:,:8].reshape(len(z),2,4,*z.shape[2:]).unbind(2)
    e,f=z[:,8:].reshape(len(z),2,2,*z.shape[2:]).unbind(2)
    return dict(role=(a+b-c-d)/4,order=(a-b+c-d)/4,cross=(a-b-c+d)/4,
                direct=(f-e)/2,word=(z[:,:4]-z[:,4:8])/2,wh=(z[:,8:10]-z[:,10:])/2)

def energies(x):
    return t.stack([v.square().sum(-1).mean(1) for v in contrasts(x).values()],1)


def learn(x,layer):
    c=contrasts(x)
    scale=layer.mlp.down_proj.weight.square().sum(0)
    strengths={k:c[k].square().mean(0)*scale for k in ("cross","direct")}
    groups={}
    for task,v in strengths.items():
        a,b=v
        common=t.minimum(a,b).topk(64).indices
        rest=t.ones_like(a,dtype=t.bool)
        rest[common]=False
        scores=[a-b,b-a,x.square().mean(0)*scale,t.rand_like(a)]
        groups[task]={"common":cpu(common).tolist()}
        for key,score in zip(["first","second","active","random"],scores):
            ids=score.masked_fill(~rest,-t.inf).topk(64).indices
            rest[ids]=False
            groups[task][key]=cpu(ids).tolist()
    write(s.out/"groups.json",groups)


class Panel:
    def __init__(self,split):
        self.rows=read(B/f"{s.tag}_{split}.json")
        self.n=len(read(B/"panel.json")[split])*24
        self.x,self.last=runner.inputs([v["ids"] for v in self.rows])
        self.idx=ar(len(self.rows))
        self.part=gpu([v["part"] for v in self.rows])
        self.name=gpu([v["end"]-1 for v in self.rows])
        self.traces=[]
        self.branches=[]
        self.head=[]
        self.units=[]
        self.rss=[]
        self.store=np.lib.format.open_memmap(s.out/"last.npy",mode="w+",dtype="float32",shape=(41,len(self.rows),s.H))

    def trace(self,k):
        h=self.x[self.idx,self.last]
        self.store[k]=cpu(h)
        unit=t.nn.functional.normalize(h[:self.n])
        self.traces.append(cpu(t.stack([energies(v[:self.n]) for v in
            [h,unit,self.x[self.idx,self.part],self.x[self.idx,self.name]]])))
        return h

    def natural(self,block,cache):
        feats=[[],[],[]]
        memories=[]
        for begin in range(0,len(self.rows),48):
            x=self.x[begin:begin+48]
            last=self.last[begin:begin+len(x)]
            loc=ar(len(x))
            mem=Cache()
            def tap(j):
                def record(module,args):
                    feats[j].append(args[0][loc,last])
                return record
            hooks=[layer.register_forward_pre_hook(tap(j)) for j,layer in enumerate(
                [block.post_attention_layernorm,block.self_attn.o_proj,block.mlp.down_proj])]
            try:
                x.copy_(block(x,position_embeddings=s.rot,past_key_values=mem if cache else None,use_cache=False))
            finally:
                for hook in hooks:
                    hook.remove()
            if cache:
                memories.append(mem.full)
        mid,head,units=[t.cat(items) for items in feats]
        self.branches.append(cpu(energies(mid[:self.n])))
        heads=s.net.config.num_attention_heads
        self.head.append(cpu(t.stack([v.reshape(len(v),v.shape[1],heads,-1).square().sum(3).mean((0,1))
                                     for v in contrasts(head[:self.n]).values()])))
        self.units.append(cpu(t.stack([v.square().mean((0,1)) for v in contrasts(units[:self.n]).values()])))
        return mid,units,tuple(t.cat(items) for items in zip(*memories))

    def finish(self):
        self.store.flush()
        z=cpu(s.score(self.x,self.last))
        assert np.isfinite(z).all()
        np.save(s.out/"scores.npy",z.reshape(-1,12,11))
        np.savez(s.out/"trace.npz",states=self.traces,mid=self.branches,head=self.head,units=self.units)
        write(s.out/"resources.json",dict(peak_host=max(self.rss),n=self.n,rows=len(self.rows),cols=s.cols,
            heads=s.net.config.num_attention_heads,kv=s.net.config.num_key_value_heads,H=s.H,
            units=s.net.config.intermediate_size))


@t.no_grad()
def execute():
    test=sys.argv[2] in ("q","g")
    s.init_scores()
    batch=Panel("test" if test else "train")
    if test:
        from p4677_cross import Interventions
        trial=Interventions(batch)
    s.log("panel "+str(len(batch.rows)),1)
    before=batch.trace(0)
    for k in range(40):
        with s.layers(k) as (block,):
            mid,units,mem=batch.natural(block,test and k>=trial.first)
            after=batch.trace(k+1)
            if test:
                trial.step(k,block,before,mid,after,units,mem)
            elif k==28:
                learn(units[:batch.n],block)
                co=contrasts(before[:batch.n])
                np.savez(s.out/"operations.npz",**{key:cpu(co[key].mean((0,1))*2) for key in ["cross","direct"]})
            del units,mem,mid
            before=after
            batch.rss.append(psutil.Process().memory_info().peak_wset)
        s.log(f"B{k}",2+int(94*(k+1)/40))
    batch.finish()
    if test:
        trial.finish(before)
    else:
        a=np.array(batch.traces)[:,0].mean(1)[:,4:]
        m=np.array(batch.branches).mean(1)[:,4:]
        ratio=np.stack([m/a[:-1],a[1:]/m],1).mean(2)
        i,j=np.unravel_index(ratio[4:33].argmin(),(29,2))
        plan=dict(block=int(i+4),branch=["attn","mlp"][j],ratio=float(ratio[i+4,j]))
        print(plan)
        write(s.out/"candidate.json",plan)


if __name__=="__main__":
    runner.B=B
    old.verify(B/"seal.json")
    if sys.argv[2] in ("q","g"):
        old.verify(B/"lock.json")
    runner.start(execute)
