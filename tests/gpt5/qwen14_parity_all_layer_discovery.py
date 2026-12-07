"""Extract frozen pilot poles from a verified native 40-layer discovery acquisition."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from urllib.parse import urlencode

import numpy as np
from filelock import FileLock
from tokenizers import Tokenizer

from qwen14_goodfire_parity_inventory import INDEX, OUT, ROOT, SNAPSHOT, WIDTH
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan

SOURCE = "routine-run-9jg1m0eb-1795087240752501800"
PARENT = ROOT / "tests/glm5/result/routine/run-9jg1m0eb"
RAW = Path("D:/ai2050_native/scratch/routine/run-9jg1m0eb")
WORK = OUT / "all-layer-record-discovery-v2"
TOKENIZER = ROOT / "models/hf/Qwen3-14B/tokenizer.json"
TOKENIZER_FILES = ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
SHARDS = [f"native-{k:02d}.npz" for k in range(16)]
METHOD = "qwen14-pilot-all-layer-record-discovery.v2"
RULES = {
    "scope": "The 1536 whole prompts from the 128 already exposed Phase 2990 families in the registered source. "
             "Only the last visible input token, at the native SwiGLU product (pre down projection). Use all fixed 400 units. "
             "No gate/up values, held-out families, new forwards, or automatic accepted labels.",
    "supports": "For sign s, the positive signed values at or above the empirical .97 quantile, "
                "up to four distinct families sorted by signed amplitude and case ID. "
                "Control minimum abs(A) within the same query rule, same terminal token and same unpadded readout position, "
                "below support abs(A) and at most the pooled median abs(A). Families cannot repeat among any pair for that pole.",
    "rule_contrast": "Within each (family, label_swap, position_swap), require three distinct rules with equal terminal position "
                     "and token ID. Average within family over eligible cells. A query wording is an exploratory candidate "
                     "if at least 96 families are eligible, at least 90% have positive signed mean in that wording and "
                     "strictly higher signed mean than BOTH other wordings, at least 3 independent supports have exact controls, "
                     "and the median family advantage over the stronger alternative is positive and >= half the pooled A IQR. "
                     "Retain contrary families. Natural target answers, syntax and prompt cues covary in these three wordings.",
}
RULE_NAMES = ("按姓名查记录", "按印刷行号查记录", "查第一条物理记录")


def read(path):
    return json.loads(path.read_bytes())


def write_rows(name, records):
    path = WORK / name
    temp = path.with_suffix(".partial")
    with temp.open("wb") as dest:
        for record in records:
            dest.write(canonical(record) + b"\n")
    temp.replace(path)


def pilot():
    data = read(OUT / "source-inventory.json")
    path = OUT / "pilot-addresses.json"
    document = read(path)
    if (data["snapshot"] != SNAPSHOT or document["snapshot"] != SNAPSHOT
            or file_sha(INDEX) != data["index_sha256"] or file_sha(path) != data["pilot_address_sha256"]):
        raise ValueError("Pilot or snapshot identity changed")
    rows = document["rows"]
    units = [sorted({r["unit"] for r in rows if r["block"] == b}) for b in range(40)]
    keys = {(r["block"],r["unit"],r["pole"]) for r in rows}
    if len(keys) != len(rows) or len(rows) != 800 or any(len(u)!=10 or min(u)<0 or max(u)>=WIDTH for u in units):
        raise ValueError("Pilot must contain 400 distinct addresses")
    if keys != {(b,u,s) for b,items in enumerate(units) for u in items for s in ("positive","negative")}:
        raise ValueError("Pilot pole keys changed")
    return rows, units, file_sha(path)


def bind(client):
    plan = read(PARENT / "protocol.json")
    review = read(PARENT / "review.json")
    if Path(review["scratch"]).resolve() != RAW.resolve() or review["server_run_id"] != SOURCE:
        raise ValueError("Source run or scratch directory identity differs")
    rows, units, pilot_sha = pilot()
    remote = client.request("/runs/" + SOURCE)
    receipt = read(PARENT / "server-receipt.json")
    if (remote["state"] != "completed" or remote["archive_state"] != "server_verified"
            or remote["plan_sha"] != digest(plan) or remote["receipt"]["receipt_sha256"] != receipt["receipt_sha256"]
            or not receipt["readback_verified"] or receipt["run_id"] != SOURCE
            or plan["acquisition"]["model_snapshot"] != SNAPSHOT
            or plan["dataset"]["exposure"] != "Previously evaluated and displayed, discovery only."
            or plan["acquisition"]["capture"]["layers"] != list(range(40))):
        raise ValueError("Source is not the verified discovery acquisition")
    names = ["questions.json","protocol.json","case_results.jsonl",*SHARDS]
    lookup = {a["name"]:a for a in remote["receipt"]["artifacts"] if a["availability"]=="uploaded"}
    refs = {n:lookup[n]["sha256"] for n in names}
    if refs["questions.json"] != plan["dataset"]["content_sha256"] or refs["protocol.json"] != file_sha(PARENT/"protocol.json"):
        raise ValueError("Frozen source protocol differs")
    tokenizer_files = {name: file_sha(TOKENIZER.parent / name) for name in TOKENIZER_FILES}
    if digest(tokenizer_files) != plan["acquisition"]["tokenizer_sha256"]:
        raise ValueError("Tokenizer bundle mismatch")
    design = {**plan, "title":"Qwen3-14B 全层固定校准名单在旧档案选源题的双极发现语境",
              "objective":"用一套已暴露原生档案为 40 层的 400 个固定单元配同词同位置弱响应，筛查三种选源问法差异。",
              "principle":RULES["supports"], "criteria":RULES["rule_contrast"],
              "hypothesis":"部分极在三种长度和末 token 可配平的选源问法中显示稳定的家族内幅度差。",
              "alternatives":"问法、所选对象、实际输出和结构位置共同变化，或只有固定题材覆盖。",
              "analysis":{"method_version":METHOD, "code_sha256":file_sha(Path(__file__)), "scoring_sha256":digest(RULES),
                          "required_artifact_roles":["questions","native_field","case_results"],
                          "selection":{"source_run":SOURCE,"source_receipt_sha256":receipt["receipt_sha256"],"pilot_sha256":pilot_sha,
                                       "source_hashes":refs,"tokenizer_files":tokenizer_files,"units":units,"rules":RULES}}}
    validate_plan(design)
    return design, receipt, rows


def matched_triplets(questions):
    groups = defaultdict(dict)
    for i,q in enumerate(questions):
        key = (q["family"],q["label_swap"],q["position_swap"])
        if q["rule"] in groups[key]:
            raise ValueError("Duplicate source condition")
        groups[key][q["rule"]] = i
    matched = defaultdict(list)
    if len(groups)!=512 or any(set(v)!={0,1,2} for v in groups.values()):
        raise ValueError("Missing source condition")
    for key,group in groups.items():
        ids = tuple(group[k] for k in range(3))
        if len({(len(questions[i]["tokens"]),questions[i]["tokens"][-1]) for i in ids})==1:
            matched[key[0]].append(ids)
    return list(sorted(matched)), [matched[k] for k in sorted(matched)], sum(map(len,matched.values()))


def pick_pairs(questions, amplitude, sign):
    signed = amplitude*sign
    threshold = float(np.quantile(signed, .97))
    weak = float(np.median(np.abs(amplitude)))
    used, supports = set(), []
    for i in sorted(range(len(questions)), key=lambda index: (-signed[index], questions[index]["id"])):
        family = questions[i]["family"]
        if signed[i] > 0 and signed[i] >= threshold and family not in used:
            used.add(family)
            supports.append(int(i))
            if len(supports)==4:
                break
    pairs = []
    for i in supports:
        q = questions[i]
        possible = [j for j,x in enumerate(questions) if x["family"] not in used and x["rule"]==q["rule"]
                    and len(x["tokens"])==len(q["tokens"]) and x["tokens"][-1]==q["tokens"][-1]
                    and abs(amplitude[j])<=weak and abs(amplitude[j])<abs(amplitude[i])]
        other = min(possible,key=lambda j:(abs(amplitude[j]),j)) if possible else None
        if other is not None:
            used.add(questions[other]["family"])
        pairs.append((i,other))
    return threshold, weak, pairs


def read_native(plan, log):
    refs = plan["analysis"]["selection"]["source_hashes"]
    units = np.asarray(plan["analysis"]["selection"]["units"])
    for name,path in (("questions.json",PARENT/"questions.json"),("case_results.jsonl",RAW/"case_results.jsonl")):
        if file_sha(path)!=refs[name]:
            raise ValueError(f"Parent archive differs: {name}")
    questions = read(PARENT/"questions.json")
    cases = [json.loads(v) for v in (RAW/"case_results.jsonl").read_bytes().splitlines()]
    if (len(questions)!=1536 or len(cases)!=1536 or len({q["id"] for q in questions})!=1536
            or Counter(q["family"] for q in questions)!=dict.fromkeys(range(128),12)):
        raise ValueError("Discovery material identity changed")
    raw = np.empty((1536,40,10),dtype=np.uint16)
    start = time.monotonic()
    for k,name in enumerate(SHARDS):
        path = RAW/name
        if file_sha(path)!=refs[name]:
            raise ValueError(f"Source shard checksum differs: {name}")
        base = k*96
        for j in range(96):
            case,q = cases[base+j],questions[base+j]
            if (case["run_id"],case["native_shard"],case["native_row"],case["case_id"],case["family_id"]) != (SOURCE,name,j,q["id"],q["family"]):
                raise ValueError("Native row mapping differs")
        with np.load(path,allow_pickle=False) as source:
            field = source["mlp_units_bf16"]
            if field.dtype != np.uint16 or field.shape != (96,40,WIDTH):
                raise ValueError("Native field shape/precision differs")
            raw[base:base+len(field)] = field[:,np.arange(40)[:,None],units]
        elapsed = time.monotonic()-start
        progress = f"Source shards {k+1}/16; elapsed {elapsed:.1f}s; remaining {elapsed*(15-k)/(k+1):.1f}s"
        print(progress, flush=True)
        print(progress, file=log, flush=True)
    return questions, cases, units, raw


def analyze(plan, addresses, run, log):
    questions, cases, units, raw = read_native(plan, log)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    for q in questions:
        if tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["tokens"]:
            raise ValueError("Question tokens differ")
    values = (raw.astype(np.uint32)<<16).view(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite native BF16 source values")
    families, matched, cells = matched_triplets(questions)
    records = []
    for r in addresses:
        b,u,pole = r["block"],r["unit"],r["pole"]
        amplitude = values[:,b,units[b].tolist().index(u)]
        sign = 1 if pole=="positive" else -1
        threshold, weak, pairs = pick_pairs(questions,amplitude,sign)
        matches = sum(j is not None for _,j in pairs)
        stats = []
        if matched:
            contrasts = np.array([(sign*amplitude[np.asarray(group)]).mean(0) for group in matched])
            spread = float(np.quantile(amplitude,.75)-np.quantile(amplitude,.25))
            for rule in range(3):
                gap = contrasts[:,rule] - contrasts[:,[k for k in range(3) if k!=rule]].max(1)
                agrees = (gap>0) & (contrasts[:,rule]>0)
                median = float(np.median(gap))
                passes = len(families)>=96 and int(agrees.sum())>=.9*len(families) and matches>=3 and median>0 and median>=spread/2
                stats.append({"rule":rule,"favoured_families":int(agrees.sum()),"median_advantage":median,
                              "passes":passes,"counterexample_families":[f for f,ok in zip(families,agrees,strict=True) if not ok]})
        description = next((f"在这一档案题的最后一个提示 token，预测「{RULE_NAMES[d['rule']]}」问法的该极幅度高于另外两种问法。"
                            for d in stats if d["passes"]),None)
        def example(i):
            if i is None:
                return None
            q=questions[i]
            return {"case_id":q["id"],"family":q["family"],"rule":q["rule"],"position":len(q["tokens"])-1,
                    "last_token":q["tokens"][-1],"a":float(amplitude[i]),"prefix_sha256":digest(q["tokens"]),
                    "native_shard":cases[i]["native_shard"],"native_row":cases[i]["native_row"]}
        records.append({**r,"snapshot":SNAPSHOT,"analysis_run":run,"actual_source":SOURCE,"exposure":"exposed_discovery",
                        "peak_threshold":threshold,"weak_threshold":weak,"matching_controls":matches,"rule_contrasts":stats,
                        "candidate_description":description,"accepted_label":None,"g_and_u":None,
                        "pairs":[{"support":example(i),"control":example(j)} for i,j in pairs]})
    np.savez_compressed(WORK/"pilot-a.npz",a=raw,units=units,case_ids=[q["id"] for q in questions])
    write_rows("case_results.jsonl",records)
    replay = [json.loads(l) for l in (WORK/"case_results.jsonl").read_bytes().splitlines()]
    with np.load(WORK/"pilot-a.npz",allow_pickle=False) as saved:
        if (replay!=records or not np.array_equal(saved["a"],raw) or not np.array_equal(saved["units"],units)
                or len({(r["block"],r["unit"],r["pole"]) for r in replay})!=800):
            raise ValueError("Pilot archive readback differs")
    return {"run":run,"source":SOURCE,"prompts":1536,"families":128,"matched_rule_triplets":cells,
            "rule_matched_families":len(families),"units":400,"poles":800,
            "poles_with_support":sum(bool(r["pairs"]) for r in records),"supports":sum(len(r["pairs"]) for r in records),
            "matched_controls":sum(r["matching_controls"] for r in records),
            "poles_with_three_controls":sum(r["matching_controls"]>=3 for r in records),
            "exploratory_rule_candidates":sum(r["candidate_description"] is not None for r in records),
            "accepted_labels_added":0,"qualified_deep_cards_added":0,"independent_holdouts":0,"new_forwards":0}


def main(client, mode):
    plan, source, addresses = bind(client)
    if mode == "prepare":
        early = client.request("/runs/record-35018544-7b1b-4897-a434-906dbea9636c")
        matches = client.request("/runs?" + urlencode({"method":METHOD,"snapshot":SNAPSHOT}))
        ack = client.preflight(plan)
        if not any(r["run_id"]==SOURCE and "same_acquisition_key" in r["reasons"] for r in ack["matches"]):
            raise ValueError("Preflight did not match the required parent")
        save(WORK/"protocol.json",plan)
        save(WORK/"preflight.json",ack)
        save(WORK/"source-receipt.json",source)
        save(WORK/"lookup.private.json",{"checked_utc":datetime.now(timezone.utc).isoformat(),
                                        "matches":[r["id"] for r in matches["items"]],"early_state":early["archive_state"]})
        print(ack["preflight_id"],ack["plan_sha256"],early["archive_state"],flush=True)
        return
    ack = read(WORK/"preflight.json")
    if digest(plan)!=ack["plan_sha256"] or plan!=read(WORK/"protocol.json"):
        raise ValueError("Plan changed since formal preflight")
    run = "q14-pilot-records-" + digest(plan)[:18]
    if any(r["run_id"]!=run and "same_analysis_key" in r["reasons"] for r in ack["matches"]):
        raise ValueError("Resolve exact existing duplicate first")
    verified_source = client.request("/runs/"+SOURCE+"/receipt?verify=true")
    if not verified_source["readback_verified"] or verified_source["receipt_sha256"]!=source["receipt_sha256"]:
        raise ValueError("Original archive no longer verifies")
    reg_file = WORK/"registration.json"
    if reg_file.exists():
        reg = client.request("/runs/"+run)
    else:
        reg = client.start(ack,run,"analysis_only","在已有开放结构题原场定位全部固定校准极，只读原生 A。",SOURCE)
        save(reg_file,reg)
    if reg["source_run_id"]!=SOURCE or reg["decision"]!="analysis_only" or reg["plan_sha"]!=digest(plan):
        raise ValueError("Wrong analysis registration")
    if reg["state"]!="running":
        remote = client.request("/runs/"+run+"/receipt?verify=true")
        if reg["state"]=="completed" and remote["readback_verified"] and all(file_sha(WORK/a["name"])==a["sha256"] for a in remote["artifacts"]):
            save(WORK/"server-receipt.json",remote)
            print("Already verified",run,flush=True)
            return
        raise ValueError("The previous attempt is terminal; keep the original record")
    start = time.monotonic()
    shutil.copyfile(__file__,WORK/Path(__file__).name)
    shutil.copyfile(PARENT/"questions.json",WORK/"questions.json")
    with (WORK/"worker.log").open("a",encoding="utf8",buffering=1) as log:
        print(datetime.now(timezone.utc).isoformat(),run,"started",file=log,flush=True)
        result = analyze(plan,addresses,run,log)
        result["cpu_seconds"] = time.monotonic()-start
        print(json.dumps(result),file=log,flush=True)
    save(WORK/"conclusion.json",result)
    save(WORK/"reproducibility.json",{"runtime":runtime_identity(),"parent_receipt":source["receipt_sha256"],
                                     "code_sha256":file_sha(Path(__file__)),"plan_sha256":digest(plan)})
    roles = {Path(__file__).name:"script","questions.json":"questions","protocol.json":"protocol","case_results.jsonl":"case_results",
             "conclusion.json":"results","worker.log":"log","reproducibility.json":"reproducibility","pilot-a.npz":"derived"}
    manifest = WORK/"artifacts.json"
    save(manifest,{"schema":"research_test_files.v1","files":[{"path":n,"role":r,"retention":"important" if r=="derived" else "core"}
                                                             for n,r in roles.items()]})
    final = client.submit(run,manifest,"completed","复用已露出的 128 个档案题家族，从全层原生 A 提取固定 800 极的发现样例与同位置对照。")
    if not final["readback_verified"] or {a["name"]:a["sha256"] for a in final["artifacts"]}!={n:file_sha(WORK/n) for n in roles}:
        raise ValueError("Archive readback is incomplete")
    print(json.dumps(result),final["receipt_sha256"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","execute"))
    p.add_argument("--token-file",type=Path)
    a=p.parse_args()
    checked_dir(WORK,128*1024**2,operation="14B 全层固定极语境")
    with FileLock(str(WORK/"workspace.lock"),timeout=0):
        main(Client(token_file=a.token_file),a.mode)
