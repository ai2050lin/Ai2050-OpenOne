"""P4672 recipient keys, true/foil/random equal-norm values, streaming FP32."""
from p4672_panel import B,U,ROOT,code,spec,read,write,sha,time,old,np,models,P
import sys
import p4671_run as base
from p4667_run import runner,s,t,ar,gpu,cpu,Cache
from p4668_run import last_score
from torch.nn.functional import normalize


def freeze():
    assert sha(U/"final.json")=="bc69df717e213995d6c1ade8674d33311c3895529155929ec49e7e877b34343a"
    files=[U/"final.json",U/"source.json",U/"panel.json",spec]
    for tag in models:
        files.extend([U/(tag+"_trial.json"),U/tag[0]/"effects.npz",P/"p4609"/(tag+".json")])
        files.extend(U/tag[0]/f"h{d}.npy" for d in (0,4,8))
    files.extend(B/f for f in ("qwen.json","glm.json","panel.json","triples.json","protocol.md"))
    files.extend(code/(f+".py") for f in ("p4672_panel","p4672_run","p4671_base","p4671_run",
                                         "p4667_run","p4668_run","p4612_base","p4609_stream","p4609_panel"))
    assert not (B/"seal.json").exists()
    write(B/"seal.json",{str(f.relative_to(ROOT)):sha(f) for f in files})


def chars(names):
    features=t.zeros(len(names),4096,device="cuda")
    for i,name in enumerate(names):
        text="^"+name.lower()+"$"
        features[i,[(131*ord(a)+ord(b))%4096 for a,b in zip(text,text[1:])]]=1
    return features


def predict(rows):
    train=read(U/(s.tag+"_trial.json"))
    ids=np.array([k for k,r in enumerate(train) if r["kind"]==0 and 2133<=r["i"]<2544])
    assert len(ids)==822
    y=gpu(np.load(U/s.tag[0]/"effects.npz")["natural"][ids])
    y=y-y.mean(1,keepdim=True)
    mu=y.mean(0)
    results={"mean":cpu(mu.expand(len(rows),-1))}

    def fit(label,x,z):
        center=x.mean(0)
        x=normalize(x-center)
        z=normalize(z-center)
        kernel=x@x.T
        kernel.diagonal().add_(1)
        results[label]=cpu((z@x.T)@t.linalg.solve(kernel,y-mu)+mu)

    fit("char",chars([train[i]["text"].splitlines()[1] for i in ids]),
        chars([r["text"].splitlines()[1] for r in rows]))
    for depth in [0,4,8]:
        old_h=gpu(np.load(U/s.tag[0]/f"h{depth}.npy")[ids])
        new_h=gpu(np.load(s.out/f"h{depth}.npy"))
        fit("name"+str(depth),old_h[:,0],new_h[:,0])
        if depth==8:
            fit("last",old_h[:,1],new_h[:,1])
            fit("query",old_h[:,3],new_h[:,2])
    assert all(np.isfinite(x).all() for x in results.values())
    np.savez(s.out/"forecast.npz",**results)
    write(s.out/"prediction.json",dict(at=time.strftime("%F %T"),sha=sha(s.out/"forecast.npz")))


def design(triples):
    operations={}
    arms={}
    for label in ("replay","zero","random","own","other","avgOwn","avgOther","stepOwn","stepOther"):
        indices=[]
        mode=next((k for k in ("avg","step") if label.startswith(k)),None)
        for row in triples:
            target=row["target"]
            source=row["own" if label.lower().endswith("own") else "other"]
            if label in ("zero","random","replay"):
                source=target
                mode=label
            key=(mode or "replace",target,source)
            indices.append(operations.setdefault(key,len(operations)))
        arms[label]=indices
    # Preserve mode batches for reproducibility, deduplicate duplicate targets.
    return list(operations),arms


def pass_arms(block,mem,states,plans,last,rotation,start,length,checks,pooled,max_name):
    keys,values=mem
    for mode,offset,ids,source in plans:
        batch=ar(len(ids))
        pos=last[ids]
        a=states[offset:offset+len(ids)]
        key=keys[ids]
        value=values[ids]
        if mode!="replay":
            local,tok=t.where(ar(max_name)[None,:]<length[ids,None])
            root=ids[local]
            donor=source[local]
            slot=start[root]+tok
            native=value[local,:,slot]
            size=native.norm(dim=-1,keepdim=True)
            if mode=="zero":
                edited=t.zeros_like(native)
            else:
                if mode=="random":
                    vector=t.randn_like(native)
                elif mode=="avg":
                    vector=pooled[donor]
                else:
                    rel=((2*tok+1)*length[donor])//(2*length[root])
                    vector=values[donor,:,start[donor]+rel]
                if mode=="step":
                    delta=vector-native
                    edited=native+.5*size*normalize(delta,dim=-1)
                    valid=delta.norm(dim=-1,keepdim=True)>1e-10
                    checks[1]=t.maximum(checks[1],t.where(valid,((edited-native).norm(dim=-1,keepdim=True)/size.clamp_min(1e-12)-.5).abs(),0.).max())
                    checks[2]+=(~valid).sum()
                else:
                    edited=size*normalize(vector,dim=-1)
                    checks[0]=t.maximum(checks[0],(edited.norm(dim=-1,keepdim=True)/size.clamp_min(1e-12)-1).abs().max())
            value[local,:,slot]=edited
        cache=Cache((key,value),batch,pos)
        rot=tuple(z[0,s.W-1].expand(len(ids),1,-1) for z in rotation)
        mask=ar(s.W)[None,:]<=pos[:,None]
        a.copy_(block(a[:,None],position_embeddings=rot,past_key_values=cache,
                      attention_mask=mask[:,None,None,:],use_cache=False)[:,0])


@t.no_grad()
def experiment():
    rows=read(B/(s.tag+".json"))
    triples=read(B/"triples.json")
    ops,arms=design(triples)
    plans=[]
    i=0
    while i<len(ops):
        mode=ops[i][0]
        stop=i+1
        while stop<min(len(ops),i+192) and ops[stop][0]==mode:
            stop+=1
        pair=gpu([op[1:] for op in ops[i:stop]])
        plans.append((mode,i,pair[:,0],pair[:,1]))
        i=stop
    targets=gpu([o[1] for o in ops])
    s.init_scores()
    x,last=runner.inputs([r["ids"] for r in rows])
    n=len(rows)
    start=gpu([r["start"] for r in rows])
    length=gpu([r["n"] for r in rows])
    max_name=int(length.max())
    mask=(ar(s.W)[None]>=start[:,None])&(ar(s.W)[None]<(start+length)[:,None])
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device="cpu").cuda()
    rotation=rope(x[:1],ar(s.W*2)[None])
    base.rotation=rotation
    base.last=last
    check=gpu(np.linspace(0,n-1,32,dtype=int))
    raw=x[check].clone()
    checks=t.zeros(3,device="cuda")
    s.log(f"rows {n} trajectories {len(ops)}",1)
    for layer in range(40):
        if layer in (0,4,8,14,20,28):
            features=t.stack([s.pool(x,mask),x[ar(n),start+length-1],x[ar(n),last]],1)
            np.save(s.out/f"h{layer}.npy",cpu(features))
        if layer==8:
            predict(rows)
            states=x[targets,last[targets]]
        with s.layers(layer) as (block,):
            raw=s.block(block,raw)
            mem=base.forward(block,x,layer>=8)
            if layer>=8:
                pooled=t.einsum("bhld,bl->bhd",mem[1],mask.float()/length[:,None])
                pass_arms(block,mem,states,plans,last,rotation,start,length,checks,pooled,max_name)
                del mem,pooled
        s.log(f"B{layer}",2+int(95*(layer+1)/40))
    natural=s.score(x,last)
    scores=cpu(last_score(states[None]))[0]
    output={key:scores[ix] for key,ix in arms.items()}
    target=[r["target"] for r in triples]
    audit=dict(norm=float(checks[0]),step=float(checks[1]),zeroDelta=int(checks[2]),
               shift=float((natural[check]-s.score(raw,last[check])).abs().max()),
               replay=float(np.abs(output["replay"]-cpu(natural)[target]).max()),operations=len(ops))
    print(audit,flush=True)
    write(s.out/"audit.json",audit)
    assert max(audit["norm"],audit["step"])<.0001 and max(audit["shift"],audit["replay"])<.005
    assert np.isfinite(scores).all() and t.isfinite(natural).all()
    np.savez(s.out/"effects.npz",natural=cpu(natural),**output)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        old.verify(B/"seal.json")
        runner.B=B
        runner.start(experiment)

