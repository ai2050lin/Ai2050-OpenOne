"""Natural forward with a gap in rotary positions. No new tokens in distance arm."""
from p4673_panel import *
from p4667_run import runner,s,t,ar,gpu,cpu,Cache

class Batch:
    def __init__(self,split):
        self.rows=read(B/f"{s.tag}_{split}.json")
        self.x,self.last=runner.inputs([r["ids"] for r in self.rows])
        self.n=len(self.rows)
        self.steps=32 if split=="train" else 33
        self.start=gpu([r["start"] for r in self.rows])
        self.end=gpu([r["end"] for r in self.rows])
        self.length=self.end-self.start
        self.gap=gpu([r["gap"] for r in self.rows])
        self.mask=(ar(s.W)[None]>=self.start[:,None])&(ar(s.W)[None]<self.end[:,None])
        self.pos=ar(s.W)[None]+s.W+4-self.last[:,None]-self.gap[:,None]*(ar(s.W)[None]<self.end[:,None])
        rope=type(s.net.model.rotary_emb)(config=s.net.config,device="cpu").cuda()
        self.rot=rope(self.x[:1],ar(2*s.W+6)[None])
        self.base=ar(96)*self.steps
        assert t.equal(self.pos[ar(self.n),self.last],t.full_like(self.last,s.W+4))

    def snapshot(self,k):
        h=self.x[self.base]
        pooled=s.pool(h,self.mask[self.base])
        last=h[ar(96),self.end[self.base]-1]
        np.save(s.out/f"h{k}.npy",cpu(t.stack([pooled,last],1)))

    def forward(self,block,collect=False):
        memory=[]
        queries=[]
        for begin in range(0,self.n,48):
            h=self.x[begin:begin+48]
            index=self.pos[begin:begin+48]
            cache=Cache()
            if collect:
                last=self.last[begin:begin+48]
                hook=block.self_attn.q_proj.register_forward_hook(
                    lambda m,a,y:queries.append(y[ar(len(h)),last]))
            try:
                out=block(h,position_embeddings=tuple(z[0,index] for z in self.rot),
                          past_key_values=cache if collect else None,use_cache=False)
                h.copy_(out)
            finally:
                if collect:
                    hook.remove()
            if collect:
                memory.append(cache.full)
        if collect:
            assert len(queries)==len(memory)
            return t.cat(queries),tuple(t.cat(z) for z in zip(*memory))


@t.no_grad()
def training():
    s.init_scores()
    batch=Batch("train")
    s.log("train 96 x 32",1)
    for k in range(40):
        if k in (0,4,8):
            batch.snapshot(k)
        with s.layers(k) as (block,):
            batch.forward(block)
        s.log("train B"+str(k),2+int(95*(k+1)/40))
    scores=cpu(s.score(batch.x,batch.last))
    assert np.isfinite(scores).all()
    np.save(s.out/"train.npy",scores.reshape(96,32,11))


def seal():
    paths=[B/k for k in ("panel.json","protocol.md","qwen_train.json","glm_train.json","qwen_test.json","glm_test.json")]
    paths.extend([U/"final.json",P/"p4671/source.json",P/"p4671/panel.json",source])
    paths.extend(code/(k+".py") for k in ["p4673_train","p4673_panel","p4672_panel","p4671_base",
                                        "p4667_run","p4668_run","p4612_base","p4609_panel","p4609_stream"])
    paths.extend(P/"p4609"/(tag+".json") for tag in models)
    assert not (B/"seal.json").exists()
    write(B/"seal.json",{str(p.relative_to(ROOT)):sha(p) for p in paths})


def run(fn):
    runner.B=B
    old.verify(B/"seal.json")
    runner.start(fn)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        seal()
    else:
        run(training)

