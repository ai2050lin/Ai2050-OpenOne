"""Q, final residual, accessible question states and value transplants."""
from p4673_train import *
from p4668_run import last_score
from torch.nn.functional import normalize

frames=[0,1,2,4,8,16]
tests=["h0","h4","h8","last"]


def forecast():
    train=B/(s.tag[0]+"t")
    values=gpu(np.load(train/"train.npy"))
    values-=values.mean(2,keepdim=True)
    name=values.mean(1,keepdim=True)
    avg=name.mean(0,keepdim=True)
    question=values.mean(0,keepdim=True)-avg
    residual=values-name-question
    out={"mean":cpu(avg.expand_as(values)),"tail":cpu((avg+question).expand_as(values))}
    for key in tests:
        file="h8" if key=="last" else key
        col=int(key=="last")
        x=gpu(np.load(train/(file+".npy"))[:,col])
        y=gpu(np.load(s.out/(file+".npy"))[:,col])
        center=x.mean(0)
        x,y=normalize(x-center),normalize(y-center)
        kernel=x@x.T
        kernel.diagonal().add_(1)
        weights=(y@x.T)@t.linalg.inv(kernel)
        original=avg+(weights@(name-avg).reshape(96,11))[:,None]
        interaction=(weights@residual.flatten(1)).reshape_as(values)
        out[key+"_name"]=cpu(original.expand_as(values))
        out[key+"_add"]=cpu(original+question)
        out[key+"_joint"]=cpu(original+question+interaction)
    assert all(np.isfinite(z).all() for z in out.values())
    np.savez(s.out/"forecast.npz",**out)
    write(s.out/"prediction.json",dict(at=time.strftime("%F %T"),sha=sha(s.out/"forecast.npz")))


class Trial:
    def __init__(self,batch,x):
        self.batch=batch
        self.arms=[]
        self.data={}
        # State at hs[8], suffix key/value source, clamped q source, geometric source, V source.
        a=batch.base[:,None]+gpu([e[0] for e in edges])
        b=batch.base[:,None]+gpu([e[1] for e in edges])
        for mask in range(8):
            self.add("c"+str(mask),a,b if mask&1 else a,b if mask&2 else a,b if mask&4 else a,a)
        for mask in range(4):
            self.add("f"+str(mask),a,b if mask&1 else a,b if mask&2 else a,None,a)
        self.add("restore",a,b,b,b,b)
        normal=batch.base[:,None]+gpu(frames)
        trans=(ar(96)^1)[:,None]*33+gpu(frames)
        different=(ar(96)^3)[:,None]*33+gpu(frames)
        for kind,donor in [("zero",normal),("true",trans),("wrong",different)]:
            self.add(kind,normal,normal,normal,None,normal,kind,donor)
            # On focus edges also clamp Q alone with each of the same donors.
            self.add("q"+kind,normal[:,:2],normal[:,:2],normal[:,:2],
                     normal[:,[1,0]],normal[:,:2],kind,donor[:,:2])
        self.locations=ar(int(batch.length.max()))
        self.err=t.zeros(2,device="cuda")
        self.values=[]
        for key,shape,opts in self.arms:
            state=opts[1]
            self.values.append(x[state,batch.last[state]])
        s.log("trajectories "+str(sum(map(len,self.values))),19)

    def add(self,key,target,state,suffix,q,geometry,mode="base",donor=None):
        vectors=[target,state,suffix,q,geometry,donor]
        flat=[v.reshape(-1) if v is not None else None for v in vectors]
        self.arms.append((key,tuple(target.shape),flat+[mode]))

    def update(self,block,queries,mem):
        batch=self.batch
        for (_,_,args),x in zip(self.arms,self.values):
            targets,_,suffix,query,geometry,donors,mode=args
            for i in range(0,len(x),256):
                cut=slice(i,i+256)
                z=x[cut]
                idx=targets[cut]
                pos=batch.last[idx]
                row=ar(len(z))
                # Same name at the same columns, donor suffix states projected into K/V.
                k=mem[0][geometry[cut]]
                v=mem[1][idx]
                loc=pos[:,None]-ar(14)[None]-1
                alt=suffix[cut]
                k[row[:,None],:,loc]=mem[0][alt[:,None],:,loc]
                v[row[:,None],:,loc]=mem[1][alt[:,None],:,loc]
                if mode!="base":
                    r,p=t.where(self.locations[None]<batch.length[idx,None])
                    here=idx[r]
                    col=batch.start[here]+p
                    if mode=="zero":
                        v[r,:,col]=0
                    else:
                        src=donors[cut][r]
                        j=((2*p+1)*batch.length[src])//(2*batch.length[here])
                        proposed=mem[1][src,:,batch.start[src]+j]
                        scale=v[r,:,col].norm(dim=-1,keepdim=True)
                        newvalue=normalize(proposed,dim=-1)*scale
                        self.err[0]=t.maximum(self.err[0],(newvalue.norm(dim=-1,keepdim=True)/scale-1).abs().max())
                        v[r,:,col]=newvalue
                cache=Cache((k,v),row,pos)
                rot=tuple(w[0,s.W+4].expand(len(z),1,-1) for w in batch.rot)
                allowed=ar(s.W)[None]<=pos[:,None]
                if query is not None:
                    q=queries[query[cut],None]
                    hook=block.self_attn.q_proj.register_forward_hook(lambda module,inputs,original:q)
                try:
                    z.copy_(block(z[:,None],position_embeddings=rot,past_key_values=cache,
                                  attention_mask=allowed[:,None,None],use_cache=False)[:,0])
                finally:
                    if query is not None:
                        hook.remove()
        # Compare natural values across different suffixes without altering them.
        root=batch.base
        delta=mem[1][root+16]-mem[1][root]
        masked=delta*batch.mask[root,None,:,None]
        self.err[1]=t.maximum(self.err[1],masked.abs().max())

    def finish(self,natural):
        result={"natural":natural}
        for (key,shape,_),x in zip(self.arms,self.values):
            result[key]=cpu(last_score(x)).reshape(*shape,11)
        a=natural[:,[e[0] for e in edges]]
        b=natural[:,[e[1] for e in edges]]
        audit=dict(norm=float(self.err[0]),nameVariation=float(self.err[1]))
        for k,expected in [("c0",a),("f0",a),("restore",b)]:
            audit[k]=float(np.abs(result[k]-expected).max())
        print(audit,flush=True)
        write(s.out/"audit.json",audit)
        assert audit["norm"]<1e-4 and max(audit.values())<.005
        assert all(np.isfinite(z).all() for z in result.values())
        np.savez(s.out/"effects.npz",**result)


@t.no_grad()
def test():
    s.init_scores()
    batch=Batch("test")
    s.log("test 96 x 33",1)
    for k in range(40):
        if k in [0,4,8,14,20,28]:
            batch.snapshot(k)
        if k==8:
            forecast()
            experiment=Trial(batch,batch.x)
        with s.layers(k) as (block,):
            result=batch.forward(block,k>=8)
            if k>=8:
                experiment.update(block,*result)
                del result
        s.log("test B"+str(k),2+int(95*(k+1)/40))
    experiment.finish(cpu(s.score(batch.x,batch.last)).reshape(96,33,11))


if __name__=="__main__":
    if sys.argv[1]=="lock":
        old.verify(B/"seal.json")
        files=[code/"p4673_test.py",B/"seal.json"]
        for tag in models:
            folder=B/(tag[0]+"t")
            assert read(folder/"plan.json")["seal"]==sha(B/"seal.json")
            files.append(folder/"done.json")
            for name,h in read(folder/"done.json").items():
                assert sha(folder/name)==h
                files.append(folder/name)
        assert not (B/"locked.json").exists()
        write(B/"locked.json",{str(p.relative_to(ROOT)):sha(p) for p in files})
    else:
        old.verify(B/"locked.json")
        run(test)

