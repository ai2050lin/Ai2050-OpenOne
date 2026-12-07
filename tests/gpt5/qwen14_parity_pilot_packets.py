"""Prepare or extract the frozen B0–B17 discovery calibration from its registered acquisition."""
import argparse
from itertools import islice
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from qwen14_goodfire_parity_inventory import INDEX, OUT, ROOT, SNAPSHOT, WIDTH
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan

SOURCE = "record-35018544-7b1b-4897-a434-906dbea9636c"
LOCAL = ROOT/"tests/gpt5/result/routine-work"/SOURCE
PARENT_PLAN = ROOT/"tests/gpt5/result/qwen14_goodfire_early_v2/plan.json"
PILOT = OUT/"pilot-addresses.json"
TOKENIZER = ROOT/"models/hf/Qwen3-14B/tokenizer.json"
STAGE = OUT/"early-discovery-v1"
METHOD = {"version": "qwen14-pole-discovery-packets-v1", "discovery_documents": 512,
          "tail_quantile": .97, "support_limit": 4, "window_tokens": 32,
          "support": "positive signed-tail values, descending, one per source document",
          "control": "same token and readout position, different document from supports, lowest abs(A) at or below discovery median abs(A); without replacement",
          "negative_result": "record missing sign, insufficient distinct documents or missing exact control; no automatic semantic promotion"}


def read(path):
    return json.loads(path.read_bytes())


def frozen_plan():
    inventory, pilot = read(OUT/"source-inventory.json"), read(PILOT)
    if (inventory["snapshot"] != SNAPSHOT or file_sha(INDEX) != inventory["index_sha256"]
            or file_sha(PILOT) != inventory["pilot_address_sha256"] or pilot["snapshot"] != SNAPSHOT):
        raise ValueError("Pilot or source snapshot changed")
    parents = {r["block"]:r["source_run"] for r in inventory["blocks"]}
    rows = [r for r in pilot["rows"] if r["source_run"] == SOURCE]
    expected = {(b,u,p) for b in range(18) for u in {r["unit"] for r in rows if r["block"]==b}
                for p in ("positive","negative")}
    if (len(rows)!=360 or len(expected)!=360 or expected!={(r["block"],r["unit"],r["pole"]) for r in rows}
            or any(parents[r["block"]]!=SOURCE or not 0<=r["unit"]<WIDTH for r in rows)):
        raise ValueError("Calibration partition differs")
    source_files = {Path(r["path"]).name:r["sha256"] for r in read(INDEX)["archive_files"]}
    names = ["questions.jsonl"]+[f"B{b}-{field}.npy" for b in range(18) for field in ("G","V","A")]
    hashes = {name:source_files[name] for name in names}
    parent = read(PARENT_PLAN)
    if parent["acquisition"]["model_snapshot"]!=SNAPSHOT or parent["dataset"]["questions_file_sha256"]!=hashes["questions.jsonl"]:
        raise ValueError("Frozen parent identity differs")
    plan = {**parent, "title":"Qwen3-14B 早段极标签校准批发现语境及匹配对照 v1",
            "objective":"为冻结的 180 个单元、360 个极提取真实激活前缀与同词同位置弱响应负例。",
            "principle":"原生 BF16 A 的有符号发现分位，记录 G、U 和可见前缀；只从发现文档读取语境。",
            "hypothesis":"发现材料可为部分极提供不同文档的强响应及匹配的弱响应。",
            "alternatives":"同 token 和位置样本不足，单极缺乏非零激活，或强响应集中在同一文档。",
            "criteria":"逐极报告实际支持数、同词同位置跨文档对照数和缺件。语境包仅作开发输入。",
            "analysis":{"method_version":METHOD["version"], "code_sha256":file_sha(Path(__file__)),
                        "scoring_sha256":digest(METHOD),"required_artifact_roles":["native_field","questions"],
                        "selection":{"source_run_id":SOURCE,"blocks":list(range(18)),"pilot_sha256":file_sha(PILOT),
                                     "source_sha256":hashes,"method":METHOD,"exposure":"historically exposed discovery only"}}}
    validate_plan(plan)
    return plan, rows, hashes


def pick_examples(activation, tokens, polarity):
    """Arguments are discovery-only matrices, one row per distinct document."""
    if (polarity not in ("positive","negative") or activation.shape!=tokens.shape or activation.ndim!=2
            or not activation.size or not np.isfinite(activation).all()):
        raise ValueError("Invalid discovery field")
    signed = activation if polarity=="positive" else -activation
    cutoff = max(0.,float(np.quantile(signed,METHOD["tail_quantile"])))
    neutral = float(np.median(np.abs(activation)))
    best = signed.argmax(axis=1)
    peaks = signed[np.arange(len(best)),best]
    supports = [(int(doc),int(best[doc])) for doc in np.argsort(-peaks,kind="stable")
                if peaks[doc]>0 and peaks[doc]>=cutoff][:METHOD["support_limit"]]
    used = {doc for doc,_ in supports}
    pairs = []
    for doc, pos in supports:
        weak = np.abs(activation[:,pos])
        candidates = [int(i) for i in np.flatnonzero((tokens[:,pos]==tokens[doc,pos]) &
                      (weak<=neutral) & (weak<abs(activation[doc,pos]))) if i not in used]
        control = min(candidates,key=lambda i:(weak[i],i)) if candidates else None
        if control is not None:
            used.add(control)
        pairs.append(((doc,pos),None if control is None else (control,pos)))
    return cutoff, neutral, pairs


def extract(plan, rows, hashes, run_id, out):
    from tokenizers import Tokenizer
    if file_sha(TOKENIZER)!=plan["acquisition"]["tokenizer_sha256"]:
        raise ValueError("Local tokenizer differs")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    if file_sha(LOCAL/"questions.jsonl")!=hashes["questions.jsonl"]:
        raise ValueError("Question file differs")
    with (LOCAL/"questions.jsonl").open("rb") as stream:
        docs = [json.loads(line) for line in islice(stream,512)]
    if (len(docs)!=512 or len({d["doc_id"] for d in docs})!=512 or len({d["prefix_sha256"] for d in docs})!=512
            or any(d["doc_index"]!=i or d["split"]!="discovery" or not d["license"] or not d["revision"]
                   or len(d["tokens"])!=1024 for i,d in enumerate(docs))):
        raise ValueError("Discovery split, document identity or material licence differs")
    positions = plan["acquisition"]["capture"]["readouts"]
    ids = np.array([[d["tokens"][pos] for pos in positions] for d in docs])
    started = time.monotonic()
    target = out/"case_results.jsonl"
    temp = out/"case_results.partial"
    total_pairs = total_supports = 0
    with temp.open("wb") as writer:
        for block in range(18):
            arrays = {}
            for field in ("G","V","A"):
                name=f"B{block}-{field}.npy"
                if file_sha(LOCAL/name)!=hashes[name]:
                    raise ValueError(f"Field identity differs: {name}")
                data=np.load(LOCAL/name,mmap_mode="r",allow_pickle=False)
                if data.shape!=(1024,len(positions),WIDTH) or data.dtype!=np.uint16:
                    raise ValueError(f"Field shape or precision differs: {name}")
                arrays[field]=data
            for row in (r for r in rows if r["block"]==block):
                fields={k:(v[:512,:,row["unit"]].astype(np.uint32)<<16).view(np.float32) for k,v in arrays.items()}
                cutoff, median, pairs=pick_examples(fields["A"],ids,row["pole"])
                def example(location):
                    if location is None:
                        return None
                    doc_index, readout=location
                    doc=docs[doc_index];pos=positions[readout];start=max(0,pos+1-METHOD["window_tokens"])
                    tokens=doc["tokens"][start:pos+1]
                    return {"doc_id":doc["doc_id"],"doc_index":doc_index,"prefix_sha256":doc["prefix_sha256"],
                            "source":doc["repo"],"revision":doc["revision"],"license":doc["license"],
                            "position":pos,"token":tokens[-1],"window_start":start,"token_ids":tokens,
                            "text":tokenizer.decode(tokens,skip_special_tokens=False),
                            "activation":{k:float(v[doc_index,readout]) for k,v in fields.items()}}
                record={**row,"snapshot":SNAPSHOT,"run_id":run_id,"split":"discovery","signed_tail":cutoff,
                        "median_absolute":median,"pairs":[{"support":example(a),"control":example(b)} for a,b in pairs],
                        "status":"discovery_material","label":None}
                writer.write(canonical(record)+b"\n")
                total_supports+=len(pairs);total_pairs+=sum(b is not None for _,b in pairs)
            writer.flush()
            elapsed=time.monotonic()-started
            print(f"B{block}: {block+1}/18, {elapsed:.1f}s elapsed, {elapsed*(17-block)/(block+1):.1f}s remaining",flush=True)
    temp.replace(target)
    with target.open("rb") as stream:
        seen=[(r["block"],r["unit"],r["pole"]) for r in map(json.loads,stream)]
    if seen!=[(r["block"],r["unit"],r["pole"]) for r in rows]:
        raise ValueError("Calibration packet readback differs")
    save(out/"conclusion.json",{"run_id":run_id,"case_results_sha256":file_sha(target),"poles":len(seen),
         "supports":total_supports,"paired_controls":total_pairs,"accepted_labels_added":0,"deep_cards_added":0})


def main(args):
    checked_dir(STAGE,128*1024**2,operation="早段极语境包")
    plan,rows,hashes=frozen_plan()
    client=Client(token_file=args.token_file)
    parent=client.request("/runs/"+SOURCE)
    if parent["plan_sha"]!=digest(read(PARENT_PLAN)) or parent["acquisition_key"]!=digest(plan["acquisition"]):
        raise ValueError("Parent acquisition changed")
    if args.preflight:
        receipt=client.preflight(plan)
        if not any(m["run_id"]==SOURCE and "same_acquisition_key" in m["reasons"] for m in receipt["matches"]):
            raise ValueError("Parent acquisition absent from formal preflight")
        save(STAGE/"protocol.json",plan);save(STAGE/"preflight.json",receipt)
        print(receipt["preflight_id"],receipt["plan_sha256"],parent["archive_state"])
        return
    run=client.request("/runs/"+args.extract)
    if (run["state"]!="running" or run["source_run_id"]!=SOURCE or run["decision"]!="analysis_only"
            or run["plan_sha"]!=digest(plan) or parent["archive_state"]!="server_verified"):
        raise ValueError("A registered running analysis of this verified acquisition is required")
    source=client.request("/runs/"+SOURCE+"/receipt?verify=true")
    available={r["name"]:r["sha256"] for r in source["artifacts"] if r["availability"]=="uploaded"}
    if not source["readback_verified"] or any(available.get(n)!=h for n,h in hashes.items()):
        raise ValueError("Required source artifacts lack verified receipts")
    # Each process uses an isolated staging directory. A successfully published run is immutable.
    dest=STAGE/run["id"]
    if dest.exists():
        raise FileExistsError("Use the existing run results and resume archiving")
    work=Path(tempfile.mkdtemp(prefix=run["id"]+".partial-",dir=STAGE))
    save(work/"protocol.json",plan);save(work/"source-receipt.json",source)
    extract(plan,rows,hashes,run["id"],work)
    work.rename(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true");mode.add_argument("--extract",metavar="REGISTERED_RUN")
    main(parser.parse_args())
