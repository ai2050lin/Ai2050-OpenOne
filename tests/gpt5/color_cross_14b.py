"""Counterbalance four color names on the original red/blue record pairs."""
from collections import defaultdict
from itertools import batched, combinations
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").exists())
sys.path[:0] = [str(ROOT / "tests/glm5"), str(ROOT)]
import color_source_receiver as source
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ENTRY = ROOT / "tests/gpt5/color_cross_14b.py"
OUT = ENTRY.parent / "result/color_cross_14b_v1"
PARENT = source.OUT / "run-storage/scratch/routine/run-uypg3pio"
LATE = ROOT / "tests/glm5/result/color_b39_direct_14b_v1/run-storage/scratch/routine/run-q93kvswx"
COLORS = "红蓝绿黄"
PALETTES = ["".join(p) for p in combinations(COLORS, 2)]
FRAMES = ("confirm", "heldout_frame")
BLOCKS = {36: [1526,11100,12899,12067,6672,15151,8584,6198], 39: [8578,720,6346,16269]}
SITES = {"B26/H36":(26,[36])}
for block, units in BLOCKS.items():
    SITES[f"B{block}/group"] = (block,units)
    SITES.update({f"B{block}/U{unit}":(block,[unit]) for unit in units})
METHOD = "color-cross-components.v1"
CHUNK = 16
read = source.read


def versions():
    return source.sources() | {ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def lineage():
    receipts = []
    for path, names in ((PARENT,("protocol.json","questions.jsonl","case_results.jsonl")),
                        (LATE,("candidate.json",))):
        ack = read(path / "server-receipt.json")
        known = {i["name"]:i["sha256"] for i in ack["artifacts"]}
        if not ack["readback_verified"] or ack["archive_state"] != "server_verified" or any(
            known[n] != file_sha(path/n) for n in names):
            raise ValueError("Source bytes differ from the registered receipt")
        receipts.append(ack["receipt_sha256"])
    rules = read(PARENT/"protocol.json")["analysis"]["selection"]
    if (rules["candidate"] != BLOCKS[36] or rules["source"] != [26,36]
            or read(LATE/"candidate.json")["units"][:4] != BLOCKS[39]):
        raise ValueError("Old candidate identity has changed")
    return receipts


def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def material(tok):
    choices = {c:[tok.encode(w,add_special_tokens=False) for w in (c,c+"色")] for c in COLORS}
    if any(len(ids)!=1 for options in choices.values() for ids in options):
        raise ValueError("The frozen first-token and full-word scoring need distinct single-token spellings")
    choices = {c:[x[0] for x in v] for c,v in choices.items()}
    if len(set(sum(choices.values(),[]))) != 8:
        raise ValueError("Answer tokens overlap")
    original = lines(PARENT / "questions.jsonl")
    result = []
    for frame in FRAMES:
        original_rows = [q for q in original if q["split"] == frame and q["contrast"]=="color_swap"]
        if len(original_rows) != 64:
            raise ValueError("Expected 32 complete source families per frame")
        for palette in PALETTES:
            remap = dict(zip("红蓝",palette,strict=True))
            for old in original_rows:
                text = old["input"]
                for idx,c in enumerate(old["assigned"]):
                    matching = [line for line in text.splitlines() if old["labels"][idx] in line and c in line]
                    if len(matching)!=1 or matching[0].count(c)!=1:
                        raise ValueError("Ambiguous source span")
                    text = text.replace(matching[0],matching[0].replace(c,remap[c]))
                full = tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=False)
                ids = tok.encode(full,add_special_tokens=False)
                old_ids = old["token"]["ids"]
                slots = old["token"]["slots"]
                changes = [j for j,(a,b) in enumerate(zip(old_ids,ids,strict=True)) if a!=b]
                predicted = [j for j,c in zip(slots,old["assigned"],strict=True) if remap[c]!=c]
                if changes != predicted or (palette=="红蓝" and full!=old["prompt"]):
                    raise ValueError("Token positions changed outside the specified color substitutions")
                result.append(old | dict(case_id=old["case_id"]+"-"+palette,parent_case=old["case_id"],
                    palette=palette,choices={c:choices[c] for c in palette},expected=remap[old["expected"]],
                    assigned=[remap[c] for c in old["assigned"]],input=text,prompt=full,token=old["token"]|{"ids":ids}))
            for pair in batched(result[-64:],2):
                source.prior.validate_pair(pair)
    return result


def prepare():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation="红蓝绿黄原题交叉与3D")
    receipts = lineage()
    rows = material(AutoTokenizer.from_pretrained(source.prior.MODEL,local_files_only=True))
    source.prior.jsonl(OUT / "questions.jsonl",rows)
    sha = file_sha(OUT/"questions.jsonl")
    old = read(PARENT/"protocol.json")
    code = versions()
    selection = dict(frames=list(FRAMES),palettes=PALETTES,sites=SITES,parent_receipts=receipts,source_files=code,
        behavior="pair and direction and both first tokens >=75% and full greedy exact >=75% in each original length/early cell; both frames per dyad; red/blue must pass",
        effect="correct-color token-group logit margin after equal-dose rotation minus after source rerouting / paired unit replacement; family equal weight; + supports correct color; actual full-vocabulary top1 and native restoration separate",
        numeric="clean margin within 0.20 and same top1 as behavior; source reconstruction P95 <=0.015; restored full logits equal clean; intervention L2 >=0.01 and control/actual 0.90..1.10",
        inclusion="each ordered color comparison >=24/32 families in each frame; discovery family exposure recorded; two new color names are transfer to previously seen text scaffolds",
        sharing="for a component all 4 colors on all 3 rivals in each frame, net mean >=0.10 and interval lower >0; additionally report which ordered pairs pass both frames",
        specificity="target passes all 3 rivals; other colors' intervals entirely inside +/-0.10 on every rival and both frames; positive target-minus-other on same family, same third-color rival and actual write doses within 10%, >=24 matched families each",
        intervals="family bootstrap 40,000 fixed-seed draws, 95% intervals Bonferroni across 15 components; conjunction across specified contrasts and frames; no significance-by-subtraction",
        scope="only these four labels, this readout and two original Chinese frames; word selectivity not semantic exclusivity")
    plan=old|dict(title="红蓝原题到绿黄的六种颜色配对与固定 B26/B36/B39 部件因果交叉",
        objective="检验同一组选源头与读出单元在不同目标颜色上的共享或选择性。",
        principle="原题只替换两个来源色词，四颜色六种配对，固定原题词位、八个 B36 和四个 B39 单元。先测自由回答，过门再做逐单元及整组、等幅方向对照与原生恢复。",
        hypothesis="选源头跨四种颜色起作用；部分下游单元的实际输出作用取决于目标颜色。",
        alternatives="竞争色、原单位置、写入量不同或分词和生成策略可产生表面色别差异。",
        criteria="两种句式分别过原行为门；使用冻结的剂量、数值、家族和等价范围检验。未过门及无力区分保留。",
        dataset=old["dataset"]|dict(id="color-cross-components",revision="1",case_count=len(rows),
            questions_file_sha256=sha,content_sha256=sha,exposure="same 64 previously examined red/blue families; literal substitution only; paired transfer, no new independent family claim",
            split_manifest_sha256=digest([(q["family_id"],q["case_id"],q["split"]) for q in rows])),
        acquisition=old["acquisition"]|dict(code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),
            environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r["token"]["ids"] for r in rows]),
            questions_file_sha256=sha,capture=dict(layers=[26,36,39],readouts=["last prompt token"],
                boundary="B26/H36 pre-O channels, record mass; B36 and B39 raw G/U/A, after-addition intervention doses, real final logits")),
        analysis=old["analysis"]|dict(method_version=METHOD,selection=selection,code_sha256=digest(code),scoring_sha256=digest(selection)),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan)
    save(OUT/"plan.json",plan)
    print(len(rows),digest(plan),flush=True)


def cpu(x):
    return x.detach().float().cpu().numpy()


def behavior(model,rows,run):
    if rows[0]["palette"]=="红蓝":
        archive = {r["case_id"]:r for r in lines(PARENT/"case_results.jsonl")}
        scored=[]
        for q in rows:
            old=archive[q["parent_case"]]
            if old["input"]!=q["prompt"] or old["expected"][0]!=q["expected"]:
                raise ValueError("Red/blue calibration identity mismatch")
            keys=("actual","actual_token_id","signed_margin","free_correct","free_ended","free_text",
                  "free_token_ids","correct_first_token","length","early")
            scored.append({k:old[k] for k in keys} | dict(reused_behavior_run=old["run_id"]))
    else:
        scored=[]
        for chunk in batched(rows,32):
            started=time.monotonic()
            initial=source.panels_for(model,chunk,started,False)
            part=[]
            for p in initial:
                for q,z,m in zip(p["rows"],p["logits"],source.get_margins(p["logits"],p["rows"]),strict=True):
                    token=int(z.argmax())
                    part.append(dict(actual=model.tok.decode([token]),actual_token_id=token,signed_margin=float(m),
                        correct_first_token=token in q["choices"][q["expected"]],length=q["length"],early=q["early"]))
            source.generation(model,chunk,part,time.monotonic())
            scored.extend(part)
    for q,r in zip(rows,scored,strict=True):
        r.update(case_id=q["case_id"],family_id=q["family_id"],input=q["prompt"],run_id=run,
                 palette=q["palette"],target=q["expected"],rival=next(c for c in q["palette"] if c!=q["expected"]),
                 split=q["split"],token_count=len(q["token"]["ids"]),effects={},missing="等待行为门")
    original=source.prior.gate(scored)
    cells={(r["length"],r["early"]) for r in scored}
    free={str(k):float(np.mean([r["free_correct"] for r in scored if (r["length"],r["early"])==k])) for k in cells}
    return scored,dict(original=original,free_cells=free,correct=sum(r["free_correct"] for r in scored),
                       count=len(scored),passed=bool(original["passed"] and min(free.values())>=.75))


def local_edits(model,layer,j,p,current,fields,doses):
    """Only the final prompt site changes. Keep original GEMM shape and native BF16 rounding."""
    t=model.t
    x=p["layers"][j].cuda()
    site=(t.arange(len(x),device="cuda"),p["c"].cuda())
    q,k,v=model.qkv(layer,x,[a.cuda() for a in p["angles"]])
    heads=model.attention(layer,q,k,v,p["mask"].cuda())
    def post(h):
        return x+layer.self_attn.o_proj(h.reshape(*x.shape[:-1],model.width).contiguous())
    original_post=post(heads)
    def mlp(y):
        return y+layer.mlp(layer.post_attention_layernorm(y))
    if j==26:
        h=heads[site].clone()
        shift,_,mass,errors=source.source_edits(model,p,site,q,k,v,h[:,36])
        changed=h.clone()
        changed[:,36]=(h[:,36].float()+shift).to(h.dtype)
        edited=post(heads.index_put(site,changed))
        delta=edited[site].float()-original_post[site].float()
        control=source.rotated(original_post[site],delta)
        restored=changed.clone()
        restored[:,36]=h[:,36]
        recovered=post(heads.index_put(site,restored))
        if not t.equal(recovered,original_post):
            raise ValueError("Head native restore differs")
        current[("B26/H36","edit")]=mlp(edited)[site].cpu()
        current[("B26/H36","control")]=mlp(original_post.index_put(site,control))[site].cpu()
        current[(26,"restore")]=mlp(recovered)[site].cpu()
        fields.update(mass=cpu(mass),source_error=cpu(errors),head=cpu(h[:,36]),rerouted_head=cpu(changed[:,36]))
        doses["B26/H36"]=cpu(t.stack((delta.norm(dim=-1),(control.float()-original_post[site].float()).norm(dim=-1)),1))
        return
    norm=layer.post_attention_layernorm(original_post)
    g,u=layer.mlp.gate_proj(norm),layer.mlp.up_proj(norm)
    a=layer.mlp.act_fn(g)*u
    native=a[site]
    donor=native[t.arange(len(x),device="cuda")^1]
    def write(mid):
        return (original_post+layer.mlp.down_proj(a.index_put(site,mid)))[site]
    y=write(native)
    fields[f"b{j}"]=cpu(t.stack([v[site][:,BLOCKS[j]] for v in (g,u,a)],1))
    for name,(block,units) in SITES.items():
        if block!=j:
            continue
        edited=native.clone()
        edited[:,units]=donor[:,units]
        changed=write(edited)
        diff=changed.float()-y.float()
        control=source.rotated(y,diff)
        edited[:,units]=native[:,units]
        recovered=write(edited)
        if not t.equal(y,recovered):
            raise ValueError("Unit native restore differs: "+name)
        # All restored components in the same block have the identical downstream input.
        current[(j,"restore")]=recovered.cpu()
        current[(name,"edit")]=changed.cpu()
        current[(name,"control")]=control.cpu()
        doses[name]=cpu(t.stack((diff.norm(dim=-1),(control.float()-y.float()).norm(dim=-1)),1))


def replay(model,chunk,records,work,index):
    panels=source.panels_for(model,chunk,time.monotonic(),True)
    states=[{} for p in panels]
    native=[{} for p in panels]
    doses=[{} for p in panels]
    now=time.monotonic()
    for j in range(26,40):
        if j%3==2 or j==39:
            source.prior.progress("cross-color native suffix",j-26,14,now,model)
        with model.block(j) as layer:
            for p,state,fields,ds in zip(panels,states,native,doses,strict=True):
                for key,query in list(state.items()):
                    state[key]=source.prior.query_step(model,layer,p,j,query.cuda())[0].cpu()
                if j in (26,36,39):
                    local_edits(model,layer,j,p,state,fields,ds)
                del p["layers"][j]
    name=f"native-{index:03d}.npz"
    values={key:np.concatenate([n[key] for n in native]) for key in native[0]}
    check_write(work,4*2**20,operation="跨颜色原场")
    np.savez_compressed(work/name,case_ids=[r["case_id"] for r in chunk],**values)
    for pi,(p,state,ds) in enumerate(zip(panels,states,doses,strict=True)):
        measured={}
        restored=True
        for key,z in state.items():
            logits=cpu(model.logits(z.cuda()))
            if key[1]=="restore":
                restored=restored and np.array_equal(logits,p["logits"])
            measured[key]=list(zip(source.get_margins(logits,p["rows"]).tolist(),logits.argmax(1).tolist()))
        for i,q in enumerate(p["rows"]):
            r=records[q["case_id"]]
            clean=float(source.get_margins(p["logits"][i:i+1],[q])[0])
            r.update(native_file=name,native_row=pi*source.BATCH+i,clean=clean,
                drift=abs(clean-r["signed_margin"]),same_first=r["actual_token_id"]==int(p["logits"][i].argmax()),
                restored=restored,source_error=float(native[pi]["source_error"][i]),missing=None)
            for obj,(block,_) in SITES.items():
                e,et=measured[obj,"edit"][i]
                c,ct=measured[obj,"control"][i]
                restored_m,restored_token=measured[block,"restore"][i]
                d,dc=map(float,ds[obj][i])
                r["effects"][obj]=dict(edit=e,control=c,edit_token=et,control_token=ct,restore=restored_m,
                    restore_token=restored_token,dose=d,control_dose=dc,matched=d>=.01 and .9<=dc/max(d,1e-12)<=1.1)
    return name


def interval(values):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return None
    draws=np.random.default_rng(312204).integers(len(values),size=(40000,len(values)))
    alpha=.025/len(SITES)
    return np.quantile(values[draws].mean(axis=1),[alpha,1-alpha]).tolist()


def classify(records,numeric):
    results={}
    for site in SITES:
        cells={}
        raw=defaultdict(dict)
        for r in records:
            arm=r["effects"].get(site)
            if not arm or not arm["matched"] or not numeric[r["split"]+r["palette"]]["passed"]:
                continue
            key=(r["split"],r["target"],r["rival"])
            if r["family_id"] in raw[key]:
                raise ValueError("Repeated family in an ordered color cell")
            raw[key][r["family_id"]]=(arm["control"]-arm["edit"],arm["dose"])
        for f in FRAMES:
            for target in COLORS:
                for rival in COLORS:
                    if target==rival:
                        continue
                    values=[x[0] for x in raw[f,target,rival].values()]
                    ci=interval(values)
                    enough=len(values)>=24
                    cells[f+target+rival]=dict(n=len(values),mean=float(np.mean(values)) if values else None,ci=ci,
                        positive=bool(enough and np.mean(values)>=.10 and ci[0]>0),
                        equivalent=bool(enough and ci[0]>-.10 and ci[1]<.10))
        transfer=[a+b for a in COLORS for b in COLORS if a!=b and all(cells[f+a+b]["positive"] for f in FRAMES)]
        select={}
        for target in COLORS:
            other=[c for c in COLORS if c!=target]
            sep={}
            for c in other:
                for rival in COLORS:
                    if rival in (target,c):
                        continue
                    for f in FRAMES:
                        a,b=raw[f,target,rival],raw[f,c,rival]
                        diff=[a[k][0]-b[k][0] for k in sorted(a.keys() & b.keys())
                              if max(a[k][1],b[k][1])<=1.1*min(a[k][1],b[k][1])]
                        ci=interval(diff)
                        sep[f+c+rival]=dict(n=len(diff),ci=ci,passed=bool(len(diff)>=24 and ci[0]>0))
            select[target]=dict(same_rival=sep,passed=all(x["passed"] for x in sep.values()) and
                all(target+c in transfer for c in other) and all(cells[f+c+r]["equivalent"]
                    for f in FRAMES for c in other for r in COLORS if c!=r))
        results[site]=dict(cells=cells,transfer=transfer,shared_all_four=len(transfer)==12,specific=select)
    return results


def collect():
    from shared.dist_protocol.mechanism_trace import GpuLease
    from kv_bf_q14 import Engine
    qfile=Path(os.environ["AI2050_TEST_QUESTIONS"])
    work=Path(os.environ["AI2050_TEST_WORK_DIR"])
    plan,pf,review=[read(qfile.parent/n) for n in ("protocol.json","preflight.json","review.json")]
    rules=plan["analysis"]["selection"]
    if (not review.get("server_run_id") or not pf.get("preflight_id") or pf["plan_sha256"]!=digest(plan)
            or rules["source_files"]!=versions() or rules["parent_receipts"]!=lineage()
            or file_sha(qfile)!=plan["dataset"]["questions_file_sha256"]):
        raise ValueError("Material, registration or candidate mismatch")
    source.prior.checked_model_snapshot()
    rows=lines(qfile)
    run=review["server_run_id"]
    records={}
    report=dict(run_id=run,state="behavior",behavior={},numeric={})
    artifacts=[dict(path="scripts.zip",role="script",retention="core")]
    with ZipFile(work/"scripts.zip","x",compression=ZIP_DEFLATED) as z:
        for filename in versions():
            z.write(ROOT/filename,filename)
    def flush():
        save(work/"conclusion.json",report)
        source.prior.jsonl(work/"case_results.jsonl",records.values())
        save(work/"artifacts.json",dict(schema="research_test_files.v1",files=artifacts))
    flush()
    groups={(f,p):[q for q in rows if q["split"]==f and q["palette"]==p] for f in FRAMES for p in PALETTES}
    with GpuLease():
        model=Engine()
        try:
            with model.t.no_grad():
                for (f,p),questions in groups.items():
                    measured,gate=behavior(model,questions,run)
                    report["behavior"][f+p]=gate
                    records.update({r["case_id"]:r for r in measured})
                    flush()
                    print("behavior",f,p,gate["correct"],gate["passed"],flush=True)
                allowed={p for p in PALETTES if all(report["behavior"][f+p]["passed"] for f in FRAMES)}
                report.update(state="interventions",qualified=sorted(allowed))
                index=0
                for (f,p),questions in groups.items():
                    subset=[records[q["case_id"]] for q in questions]
                    if p not in allowed or "红蓝" not in allowed:
                        for r in subset:
                            r["missing"]="本色对或红蓝校准未通过两种句式的原行为门"
                        flush()
                        continue
                    for chunk in batched(questions,CHUNK):
                        name=replay(model,chunk,records,work,index)
                        index+=1
                        artifacts.append(dict(path=name,role="native_field",retention="important"))
                        flush()
                    drift=max(r["drift"] for r in subset)
                    error=float(np.quantile([r["source_error"] for r in subset],.95))
                    good=drift<=.20 and error<=.015 and all(r["same_first"] and r["restored"] for r in subset)
                    report["numeric"][f+p]=dict(drift=drift,p95=error,passed=good)
                    flush()
        finally:
            model.close()
    # Keep the large ordered-cell evidence as a hashed artifact; the summary fits the workspace manifest.
    all_effects=classify(list(records.values()),report["numeric"])
    save(work/"specificity.json",all_effects)
    artifacts.append(dict(path="specificity.json",role="derived",retention="important"))
    report.update(state="completed",classified={s:dict(transfer=r["transfer"],shared=r["shared_all_four"],
                  specific=[c for c,x in r["specific"].items() if x["passed"]]) for s,r in all_effects.items()})
    flush()


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:]==["collect"]:
        collect()
    else:
        raise SystemExit("expected prepare or collect")
