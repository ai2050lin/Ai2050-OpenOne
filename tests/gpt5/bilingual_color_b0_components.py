"""Separate the original B0 attention/MLP writes and test localized geometry edits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/"deploy/storage_policy.json").is_file())
sys.path[:0]=[str(ROOT),str(ROOT/"tests/gpt5"),str(ROOT/"tests/glm5")]
from deploy.storage_policy import check_write,checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import canonical,digest,file_sha
from bilingual_color_hidden_geometry import BATCH,MODEL,SNAPSHOT,TOKENIZER_SHA,WIDTH,read

OUT=ROOT/"tests/gpt5/result/bilingual_color_b0_components_v1"
PARENT=ROOT/"tests/gpt5/result/routine-work/run-bto_smpd"
SEED=371201
BOOT=3999
COUNTS={"head":3,"mlp":32,"coordinate":128}
STAGES=("input","post_attention","post_mlp")


def prepare():
    parent_receipt=read(OUT/"parent-receipt.json")
    if not parent_receipt["readback_verified"]:
        raise ValueError("Parent archive must verify before registration")
    originals={a["name"]:a["sha256"] for a in parent_receipt["artifacts"] if a["availability"]=="uploaded"}
    source=PARENT/"questions.json"
    if file_sha(source)!=originals["questions.json"]:
        raise ValueError("Original materials mismatch")
    data=read(source)
    splits={}
    for lang,families in data["languages"].items():
        discover=[];test=[]
        for is_core in (False,True):
            indices=[i for i,group in enumerate(families) if group["core"]==is_core]
            indices.sort(key=lambda i:hashlib.sha256(f'{SEED}:{lang}:{families[i]["entries"][0]["word"]}'.encode()).digest())
            cutoff=len(indices)//2
            discover.extend(indices[:cutoff]);test.extend(indices[cutoff:])
        splits[lang]={"discovery":sorted(discover),"withheld":sorted(test)}
    data.update(splits=splits,parent_run=parent_receipt["run_id"],parent_manifest=parent_receipt["manifest_sha256"],
                parent_artifacts={name:originals[name] for name in ["questions.json","span-index.json","native-en.npz","native-zh.npz"]})
    material=OUT/"b0_questions.json"
    save(material,data)
    inputs,code=file_sha(material),file_sha(Path(__file__))
    dependencies={name:file_sha(ROOT/name) for name in (
        "tests/gpt5/bilingual_color_hidden_geometry.py","tests/gpt5/c022_bounded_bf16_reader.py","tests/glm5/kv_bf_q14.py")}
    count=sum(len(f["entries"])*3 for rows in data["languages"].values() for f in rows)
    plan={
        "schema":"research_test_plan.v1","kind":"real","title":"Qwen3-14B B0 中英文颜色词注意力及 MLP 写入分解与局部干预",
        "objective":"按原词和匹配对照测量 B0 顺序写入的余弦差变化，并在留出词和句式验证局部头、MLP 单元及坐标。",
        "principle":"使用原生 BF16 的 h0、h0+attention、h0+attention+MLP。冻结一阶定位，再做真实原生组件阻断与等实际剂量对照。",
        "hypothesis":"至少一个 B0 原生写入阶段明显改变组内相似度优势，部分原生部件对该优势有特异贡献。",
        "alternatives":"公共上下文方向、词形、权重共线、非线性余弦分母、顺序依赖、实际写入剂量不等。",
        "criteria":"阶段优先看原始词末差与词组配对 95%区间，并报告去均值与中文无共享词形敏感性。定位严格在第一句式与发现词排名，两个其他句式与另一半词冻结评估。单个和小组合计每语种6项，12项校正。要求两句式原生效应和相对等量对照均为正，且配对 1-.05/12 区间下限均 >0。",
        "domains":["KN"],"family_ids":["bilingual-color-hidden-geometry","b0-color-write-decomposition"],
        "entrypoint_sha256":code,"execution_args":[],
        "dataset":{"id":"qwen14-bilingual-color-b0-reuse-phase3712","revision":"v1","content_sha256":inputs,
                   "questions_file_sha256":inputs,"split_manifest_sha256":digest(splits),"case_count":count,
                   "exposure":"已看过 Phase 3712 原始 h0 和 h1 整组曲线。B0 部件内部与候选编辑尚未用于选点。词表和对照完全复用。"},
        "acquisition":{"model_id":"Qwen3-14B","model_snapshot":SNAPSHOT,"tokenizer_sha256":TOKENIZER_SHA,
                       "inputs_sha256":inputs,"entrypoint_sha256":code,"questions_file_sha256":inputs,
                       "code_sha256":digest({"script":code,"dependencies":dependencies}),
                       "environment_sha256":digest(runtime_identity()),"precision":"native BF16 CUDA, FP64 cosine, FP32 attribution",
                       "seed":SEED,"generation":{"script_args":[],"steps":0,"batch":BATCH},
                       "capture":{"layers":[0,1],"readouts":["last token of the target word"],"boundary":"h0, after B0 O write, after B0 down write"}},
        "analysis":{"method_version":"bilingual-color-b0-components.v1","code_sha256":code,"scoring_sha256":code,
                    "selection":{"source_receipt":parent_receipt["receipt_sha256"],"helpers":dependencies,
                                 "parts":COUNTS,"single":1,"bootstrap":BOOT,"gpu_budget_minutes":45,
                                 "match":"same count, nearest log RMS of the discovery write; also equal residual dose per case",
                                 "discovery_frame":0,"test_frames":[1,2],"split_manifest_sha":digest(splits)},
                    "required_artifact_roles":["results","case_results","native_field","reproducibility"]},
    }
    save(OUT/"plan.json",plan)
    print(f"Frozen {count} original inputs with { {k:{x:len(v) for x,v in s.items()} for k,s in splits.items()} }",flush=True)


def bf(x):
    import torch

    return x.contiguous().view(torch.uint16).cpu().numpy()


def f64(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def conserve(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if (norm<=0).any() or not np.isfinite(norm).all():
        raise ValueError("Invalid residual for cosine normalization")
    return x/norm,norm


def geometry(x,center=False):
    if center:
        x=x-x[...,1:,:].mean(axis=(-3,-2),keepdims=True)
    u,_=conserve(x)
    a=u[...,0,:]
    c=u[...,1:,:].mean(axis=-2)
    return a@a.swapaxes(-1,-2),a@c.swapaxes(-1,-2)


def differential(x):
    n,g,_=x.shape
    u,norm=conserve(x)
    target=u[:,0];other=u[:,1:].mean(axis=1)
    differential=np.empty_like(x)
    color=target.sum(axis=0)-target
    differential[:,0]=2*color-(other.sum(axis=0)-other)
    differential[:,1:]=-color[:,None]/(g-1)
    differential/=n*(n-1)
    return (differential-u*np.sum(differential*u,axis=-1,keepdims=True))/norm


def report(rows,mask,alpha=.05):
    n=mask.shape[0]
    x=np.asarray(rows)*mask
    v=x.sum(axis=(-2,-1))/mask.sum()
    frequencies=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=BOOT)
    denom=np.einsum("bi,ij,bj->b",frequencies,mask.astype(float),frequencies,optimize=True)
    good=denom>0
    repeat=np.einsum("bi,ij,bj->b",frequencies[good],x.mean(axis=0),frequencies[good],optimize=True)/denom[good]
    return {"mean":float(v.mean()),"frames":v.tolist(),"ci":np.quantile(repeat,[alpha/2,1-alpha/2]).tolist()}


def match_group(ranked,energy,n):
    group=ranked[:n].tolist()
    available=set(range(len(energy)))-set(ranked[:max(n,1)])
    for i in group:
        available.discard(i)
    matched=[]
    e=np.log(np.maximum(energy,1e-20))
    for target in group:
        if not available:
            raise ValueError("No disjoint control group")
        best=min(available,key=lambda k:(abs(e[k]-e[target]),k))
        available.remove(best)
        matched.append(best)
    return {"target":group,"control":matched}


def select(model,layer,base,discover):
    t=model.t
    ix=np.asarray(discover)
    def gpu(x):
        return t.as_tensor(x.reshape(-1,x.shape[-1]),dtype=t.float32,device="cuda")
    x,pa,y=[f64(base[k][0,ix]) for k in STAGES]
    grad_a,grad_y=differential(pa),differential(y)
    z=gpu(f64(base["z"][0,ix]))
    a=gpu(f64(base["a"][0,ix]))
    wo=layer.self_attn.o_proj.weight.float()
    wd=layer.mlp.down_proj.weight.float()
    h_scores=((gpu(grad_a)@wo)*z).reshape(-1,40,128).sum((0,2))
    h_energy=t.stack([((z[:,h*128:(h+1)*128]@wo[:,h*128:(h+1)*128].T)**2).sum(dim=1).mean() for h in range(40)])
    m_scores=((gpu(grad_y)@wd)*a).sum(0)
    m_energy=(a*a).mean(0)*(wd*wd).sum(0)
    c_scores=(grad_y*(y-x)).sum(axis=(0,1))
    c_energy=((y-x)**2).mean(axis=(0,1))
    scores={"head":h_scores.cpu().numpy(),"mlp":m_scores.cpu().numpy(),"coordinate":c_scores}
    energies={"head":h_energy.cpu().numpy(),"mlp":m_energy.cpu().numpy(),"coordinate":c_energy}
    selected={}
    for key,size in COUNTS.items():
        ranked=np.argsort(-scores[key],kind="stable")
        selected[key]={f"n{k}":match_group(ranked,energies[key],k) for k in (1,size)}
    return selected,{f"{part}_{metric}":values for metric,groups in (("score",scores),("rms_squared",energies))
                     for part,values in groups.items()}


def capture(data,out):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from long_color_binding import progress

    for name,expected in data["parent_artifacts"].items():
        if file_sha(PARENT/name)!=expected:
            raise ValueError(f"Original field hash mismatch: {name}")
    for item in data["identity"]:
        source=MODEL/item["path"]
        print(f"Model snapshot: {source.name}",flush=True)
        if source.stat().st_size!=item["bytes"] or file_sha(source)!=item["sha256"]:
            raise ValueError(f"Checkpoint component changed: {source.name}")
    indexing=read(PARENT/"span-index.json")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native CUDA BF16 is required")
    torch.set_float32_matmul_precision("highest")
    started=time.monotonic()
    capture_audit={}
    files=[]
    with GpuLease(),torch.inference_mode():
        model=bounded_engine(Engine)()
        try:
            with model.block(0) as layer:
                for lang,families in data["languages"].items():
                    n=len(families)
                    g=len(families[0]["entries"])
                    items=[r["frames"][f] for f in range(3) for family in families for r in family["entries"]]
                    base_chunks=[]
                    chunks=[]
                    collect=layer.mlp
                    progress(f"B0 clean {lang}",0,len(items),started,model)
                    for first in range(0,len(items),BATCH):
                        rows=items[first:first+BATCH]
                        width=max(len(r["ids"]) for r in rows)
                        ids=torch.as_tensor([r["ids"]+[model.tok.pad_token_id]*(width-len(r["ids"])) for r in rows],device="cuda")
                        pos=torch.arange(width,device="cuda")[None].expand(len(rows),width)
                        mask=torch.ones((width,width),dtype=torch.bool,device="cuda").tril()[None,None]
                        end=(torch.arange(len(rows),device="cuda"),torch.tensor([r["word_positions"][-1] for r in rows],device="cuda"))
                        x=model.decoder.embed_tokens(ids)
                        q,k,v=model.qkv(layer,x,model.rope(x,pos))
                        z=model.attention(layer,q,k,v,mask).reshape_as(x).contiguous()
                        pa=x+layer.self_attn.o_proj(z)
                        u=layer.post_attention_layernorm(pa)
                        a=collect.act_fn(collect.gate_proj(u))*collect.up_proj(u)
                        y=pa+collect.down_proj(a)
                        base_chunks.append({k:bf(v[end]) for k,v in zip((*STAGES,"z","a"),(x,pa,y,z,a),strict=True)})
                        chunks.append((first,x.cpu(),z.cpu(),a.cpu(),pa.cpu(),y.cpu(),end))
                        if len(chunks)%20==0 or first+len(rows)==len(items):
                            progress(f"B0 clean {lang}",first+len(rows),len(items),started,model)
                        if time.monotonic()-started>=45*60:
                            raise TimeoutError("GPU test budget exhausted")
                    bases={k:np.concatenate([b[k] for b in base_chunks]).reshape(3,n,g,-1) for k in base_chunks[0]}
                    with np.load(PARENT/f"native-{lang}.npz",allow_pickle=False) as parent:
                        where=np.array(indexing[lang][1:])-1
                        for k,l in ((STAGES[0],"l00"),(STAGES[2],"l01")):
                            if not np.array_equal(bases[k].reshape(-1,WIDTH),parent[l][where]):
                                raise ValueError(f"Original {lang} {k} rows did not reproduce bitwise")
                    targets,rankings=select(model,layer,bases,data["splits"][lang]["discovery"])
                    save(out/f"selection-{lang}.json",targets)
                    np.savez_compressed(check_write(out/f"ranking-{lang}.npz",2*2**20),**rankings)
                    np.savez_compressed(check_write(out/f"clean-b0-{lang}.npz",200*2**20),**bases)
                    ids=np.array([frame*n*g+i*g+j for frame in (1,2) for i in data["splits"][lang]["withheld"] for j in range(g)])
                    arms={}
                    progress(f"B0 localized edits {lang}",0,len(chunks),started,model)
                    for batch_index,(first,x0,z0,a0,pa0,y0,end) in enumerate(chunks):
                        hits=ids[(ids>=first)&(ids<first+x0.shape[0])]-first
                        if not len(hits):
                            continue
                        x,z,a,pa,y=[t.cuda() for t in (x0,z0,a0,pa0,y0)]
                        def store(name,value):
                            arms.setdefault(name,[]).append(bf(value[end][hits]))
                        store("attention_off",x+collect(layer.post_attention_layernorm(x)))
                        for part,counts in targets.items():
                            for count,variant in counts.items():
                                for arm,indices in variant.items():
                                    name=f"{part}_{count}_{arm}"
                                    if part=="head":
                                        edited=z.clone().reshape(*z.shape[:-1],40,128)
                                        edited[:,:,indices]=0
                                        receiver=x+layer.self_attn.o_proj(edited.reshape_as(z))
                                        store(name+"_post_attention",receiver)
                                        value=receiver+collect(layer.post_attention_layernorm(receiver))
                                    elif part=="mlp":
                                        edited=a.clone()
                                        edited[:,:,indices]=0
                                        value=pa+collect.down_proj(edited)
                                    else:
                                        value=y.clone()
                                        value[:,:,indices]=x[:,:,indices]
                                    store(name,value)
                        if (batch_index+1)%20==0 or batch_index==len(chunks)-1:
                            progress(f"B0 localized edits {lang}",batch_index+1,len(chunks),started,model)
                        if time.monotonic()-started>=45*60:
                            raise TimeoutError("GPU test budget exhausted")
                    data_out={k:np.concatenate(v) for k,v in arms.items()}
                    if any(len(a)!=len(ids) for a in data_out.values()):
                        raise ValueError("Missing holdout edit rows")
                    np.savez_compressed(check_write(out/f"edits-b0-{lang}.npz",300*2**20),ids=ids,**data_out)
                    capture_audit[lang]={"bitwise_rows":len(items),"heldout_rows":len(ids),"selections":targets}
                    files.extend([f"clean-b0-{lang}.npz",f"edits-b0-{lang}.npz",f"selection-{lang}.json",f"ranking-{lang}.npz"])
        finally:
            model.close()
    save(out/"capture-audit.json",{"by_language":capture_audit,"elapsed_seconds":time.monotonic()-started})
    return files


def score(data,out,artifacts):
    stages,localized,cases={},{},[]
    for lang,families in data["languages"].items():
        n=len(families)
        g=len(families[0]["entries"])
        names=[family["entries"][0]["word"] for family in families]
        off=~np.eye(n,dtype=bool)
        no_shared=off.copy()
        if lang=="zh":
            for i,j in zip(*np.where(off)):
                a,b=(families[k]["entries"][0] for k in (i,j))
                if set(a["word"])&set(b["word"]) or any(
                    {u["ids"][p] for p in u["word_positions"]}&{v["ids"][p] for p in v["word_positions"]}
                    for u,v in zip(a["frames"],b["frames"],strict=True)):
                    no_shared[i,j]=False
        with np.load(out/f"clean-b0-{lang}.npz",allow_pickle=False) as native:
            x={k:f64(native[k]) for k in STAGES}
        stages[lang]={}
        for panel in ("core","all"):
            idx=[i for i,f in enumerate(families) if f["core"] or panel=="all"]
            masks={"raw":off[np.ix_(idx,idx)],"centered":off[np.ix_(idx,idx)]}
            if lang=="zh":
                masks["without_shared_form"]=no_shared[np.ix_(idx,idx)]
            stages[lang][panel]={}
            for variant,mask in masks.items():
                rows={}
                for stage,value in x.items():
                    within,between=geometry(value[:,idx],variant=="centered")
                    rows[stage]=within-between
                da=rows[STAGES[1]]-rows[STAGES[0]]
                dm=rows[STAGES[2]]-rows[STAGES[1]]
                stages[lang][panel][variant]={**{stage:report(v,mask) for stage,v in rows.items()},
                    "attention_increment":report(da,mask),"mlp_increment":report(dm,mask),
                    "attention_minus_mlp":report(da-dm,mask)}
                if panel=="all" and variant=="raw":
                    for frame in range(3):
                        for i,group in enumerate(families):
                            r=group["entries"][0]
                            cases.append({"case_id":f"{lang}:{frame}:{names[i]}","family_id":names[i],
                                "actual_input":r["frames"][frame],
                                "stage_gaps":{stage:float(v[frame,i,mask[i]].mean()) for stage,v in rows.items()}})
        held=data["splits"][lang]["withheld"]
        size=len(held)
        m=~np.eye(size,dtype=bool)
        base=x["post_mlp"][1:,held]
        after=x["post_attention"][1:,held]
        x0=x["input"][1:,held]
        def matrix(values,center=False):
            a,b=geometry(values,center)
            return a-b
        localized[lang]={}
        selected=read(out/f"selection-{lang}.json")
        with np.load(out/f"edits-b0-{lang}.npz",allow_pickle=False) as edits:
            expected=[f*n*g+i*g+j for f in (1,2) for i in held for j in range(g)]
            if edits["ids"].tolist()!=expected:
                raise ValueError("Edited heldout identities changed")
            def arm(name):
                return f64(edits[name]).reshape(2,size,g,WIDTH)
            localized[lang]["whole_attention_removed"]=report(matrix(base)-matrix(arm("attention_off")),m)
            localized[lang]["whole_mlp_removed"]=report(matrix(base)-matrix(after),m)
            localized[lang]["whole_attention_effect_if_mlp_off"]=report(matrix(after)-matrix(x0),m)
            for site,groups in selected.items():
                for budget,entries in groups.items():
                    name=f"{site}_{budget}"
                    target=arm(name+"_target")
                    control=arm(name+"_control")
                    effect=matrix(base)-matrix(target)
                    control_effect=matrix(base)-matrix(control)
                    delta_t=target-base
                    delta_c=control-base
                    target_norm=np.linalg.norm(delta_t,axis=-1)
                    control_norm=np.linalg.norm(delta_c,axis=-1)
                    comparable=(control_norm>0)|(target_norm==0)
                    dose=np.divide(target_norm,control_norm,out=np.zeros_like(target_norm),where=control_norm>0)
                    equal=base+delta_c*dose[...,None]
                    specific=matrix(equal)-matrix(target)
                    e=report(effect,m,.05/12);s=report(specific,m,.05/12)
                    result={"indices":entries,"effect":e,"matched_native_effect":report(control_effect,m),
                            "equal_dose_specificity":s,"centered_effect":report(matrix(base,True)-matrix(target,True),m),
                            "dose_rms":{"target":float(np.sqrt(np.mean(target_norm**2))),
                                        "control":float(np.sqrt(np.mean(control_norm**2))),
                                        "comparable":int(comparable.sum()),"total":int(comparable.size)},
                            "passed":bool(comparable.all() and min(e["frames"]+s["frames"])>0 and e["ci"][0]>0 and s["ci"][0]>0)}
                    if site=="head":
                        mid=arm(name+"_target_post_attention")
                        result["post_attention_effect"]=report(matrix(after)-matrix(mid),m)
                    localized[lang][name]=result
    save(out/"stage-components.json",stages)
    save(out/"localized-edits.json",localized)
    check_write(out/"case_results.jsonl",len(cases)*1200).write_bytes(b"".join(canonical(row)+b"\n" for row in cases))
    headline={lang:{panel:{key:round(vals["raw"][key]["mean"],7) for key in (
        *STAGES,"attention_increment","mlp_increment","attention_minus_mlp")} for panel,vals in panels.items()}
        for lang,panels in stages.items()}
    passed={lang:[k for k,v in groups.items() if v.get("passed")] for lang,groups in localized.items()}
    save(out/"conclusion.json",{"model_snapshot":SNAPSHOT,"parent":data["parent_run"],"stages":headline,
                                "localized_passing":passed,"scope":"B0 word-end cosine geometry, no output behavior claim"})
    save(out/"artifacts.json",{"schema":"research_test_files.v1","files":[
        *[{"path":name,"role":"native_field" if "-b0-" in name else "reproducibility",
           "retention":"important" if "-b0-" in name else "core"} for name in artifacts],
        *[{"path":name,"role":"reproducibility","retention":"core"}
          for name in ("stage-components.json","localized-edits.json","capture-audit.json")]]})


def run():
    out=checked_dir(os.environ["AI2050_TEST_WORK_DIR"],2*2**30)
    path=Path(os.environ["AI2050_TEST_QUESTIONS"])
    plan=read(out.parent.parent/"routine"/out.name/"protocol.json")
    assert file_sha(path)==plan["acquisition"]["inputs_sha256"]
    for name,expected in plan["analysis"]["selection"]["helpers"].items():
        assert file_sha(ROOT/name)==expected
    data=read(path)
    artifacts=capture(data,out)
    score(data,out,artifacts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    prepare() if p.parse_args().prepare else run()
