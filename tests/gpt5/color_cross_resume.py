"""Resume the frozen four-color protocol after a native Windows process exit."""
from itertools import batched
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"deploy/storage_policy.json").is_file())
sys.path.insert(0, str(ROOT/"tests/gpt5"))
import color_cross_14b as experiment
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ENTRY = ROOT/"tests/gpt5/color_cross_resume.py"
OUT = experiment.OUT
PREVIOUS = ROOT/"tests/gpt5/result/routine-work/run-mc7w4r26"
RECEIPT = "22c2b8571fc2faf87eccd00d858d1e9658427f6dc4d1b54957979dec17b6f11d"
read = experiment.read


def files():
    return experiment.versions() | {ENTRY.relative_to(ROOT).as_posix(): file_sha(ENTRY)}


def previous():
    receipt = read(PREVIOUS/"server-receipt.json")
    original = read(OUT/"plan.json")
    if (not receipt["readback_verified"] or receipt["receipt_sha256"] != RECEIPT
            or digest(original) != receipt["plan_sha256"]):
        raise ValueError("Interrupted registration identity mismatch")
    proofs = {v["name"]: v["sha256"] for v in receipt["artifacts"]}
    for key in ("questions.jsonl","protocol.json","case_results.jsonl","conclusion.json"):
        if file_sha(PREVIOUS/key) != proofs[key]:
            raise ValueError("Archived partial result changed")
    result = read(PREVIOUS/"conclusion.json")
    rows = experiment.lines(PREVIOUS/"case_results.jsonl")
    if result["state"] != "behavior" or any(r["effects"] or r["run_id"] != receipt["run_id"] for r in rows):
        raise ValueError("The parent must consist only of verified behavioral data")
    return original, receipt["run_id"], rows, result["behavior"]


def prepare():
    original, run, _, _ = previous()
    if experiment.versions() != original["analysis"]["selection"]["source_files"]:
        raise ValueError("Original scientific code changed")
    sha = file_sha(ENTRY)
    acquisition = original["acquisition"] | dict(entrypoint_sha256=sha,code_sha256=digest(files()),
        repair_of=run,partial_receipt=RECEIPT,checkpoint="atomic per behavior batch and per 16-case native file; sequential workers")
    plan = original | dict(entrypoint_sha256=sha,acquisition=acquisition,
        title=original["title"]+"（断点续采）",analysis=original["analysis"]|dict(code_sha256=digest(files())))
    validate_plan(plan)
    save(OUT/"resume-plan.json",plan)
    print(digest(plan),flush=True)


def gate(rows):
    cells = {(r["length"],r["early"]) for r in rows}
    free = {str(k):float(np.mean([r["free_correct"] for r in rows if (r["length"],r["early"])==k])) for k in cells}
    base = experiment.source.prior.gate(rows)
    return dict(original=base,free_cells=free,correct=sum(r["free_correct"] for r in rows),
                count=len(rows),passed=bool(base["passed"] and min(free.values())>=.75))


def context():
    qfile = Path(os.environ["AI2050_TEST_QUESTIONS"])
    work = Path(os.environ["AI2050_TEST_WORK_DIR"])
    plan,pf,review = [read(qfile.parent/n) for n in ("protocol.json","preflight.json","review.json")]
    original,parent,partial,gates = previous()
    if (not review.get("server_run_id") or not pf.get("preflight_id") or pf["plan_sha256"]!=digest(plan)
            or plan["acquisition"]["partial_receipt"]!=RECEIPT or plan["acquisition"]["repair_of"]!=parent
            or plan["acquisition"]["code_sha256"]!=digest(files()) or plan["analysis"]["selection"]!=original["analysis"]["selection"]
            or experiment.lineage()!=plan["analysis"]["selection"]["parent_receipts"]
            or file_sha(qfile)!=original["dataset"]["questions_file_sha256"]):
        raise ValueError("Unregistered or stale execution inputs")
    return work,review["server_run_id"],experiment.lines(qfile),partial,gates


def worker():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    work,run,questions,partial,parent_gates = context()
    cache = work/"batch-checkpoints"
    cache.mkdir(exist_ok=True)
    artifacts = [dict(path="scripts.zip",role="script",retention="core")]
    report = dict(run_id=run,state="behavior",behavior={},numeric={})
    records = {}
    def flush():
        save(work/"conclusion.json",report)
        experiment.source.prior.jsonl(work/"case_results.jsonl",records.values())
        save(work/"artifacts.json",dict(schema="research_test_files.v1",files=artifacts))
    groups = {(frame,palette):[q for q in questions if (q["split"],q["palette"])==(frame,palette)]
              for frame in experiment.FRAMES for palette in experiment.PALETTES}
    prior = {r["case_id"]:r for r in partial}
    experiment.source.prior.checked_model_snapshot()
    with GpuLease():
        model=Engine()
        try:
            with model.t.no_grad():
                for (frame,palette),group in groups.items():
                    panel=frame+palette
                    measured=[]
                    for n,part in enumerate(batched(group,32)):
                        key=f"behavior-{panel}-{n}"
                        js=cache/(key+".json")
                        ids=[q["case_id"] for q in part]
                        if panel in parent_gates:
                            batch=[prior[i] | dict(run_id=run,reused_behavior_run=prior[i].get("reused_behavior_run",prior[i]["run_id"])) for i in ids]
                            if any(r["input"]!=q["prompt"] for q,r in zip(part,batch,strict=True)):
                                raise ValueError("Archived input changed")
                        elif js.is_file():
                            batch=read(js)
                        else:
                            save(work/"active-batch.json",dict(key=key))
                            batch,_=experiment.behavior(model,part,run)
                            save(js,batch)
                        if [r["case_id"] for r in batch]!=ids or any(r["run_id"]!=run for r in batch):
                            raise ValueError("Behavior checkpoint identity mismatch")
                        measured.extend(batch)
                    tested=gate(measured)
                    if panel in parent_gates and tested!=parent_gates[panel]:
                        raise ValueError("Behavior gate did not reproduce from verified rows")
                    records.update({r["case_id"]:r for r in measured})
                    report["behavior"][panel]=tested
                    flush()
                    print("behavior",panel,tested["correct"],tested["passed"],flush=True)
                allowed={p for p in experiment.PALETTES if all(report["behavior"][f+p]["passed"] for f in experiment.FRAMES)}
                report.update(state="interventions",qualified=sorted(allowed))
                index=0
                for (frame,palette),group in groups.items():
                    if palette not in allowed or "红蓝" not in allowed:
                        for q in group:
                            records[q["case_id"]]["missing"]="本色对或红蓝校准未通过两种句式的原行为门"
                        flush()
                        continue
                    for part in batched(group,experiment.CHUNK):
                        key=f"native-{index:03d}"
                        js=cache/(key+".json")
                        ids=[q["case_id"] for q in part]
                        if js.is_file():
                            stored=read(js)
                            if (file_sha(work/(key+".npz"))!=stored["sha256"] or [r["case_id"] for r in stored["rows"]]!=ids
                                    or any(r["run_id"]!=run for r in stored["rows"])):
                                raise ValueError("Native checkpoint identity mismatch")
                            records.update({r["case_id"]:r for r in stored["rows"]})
                        else:
                            save(work/"active-batch.json",dict(key=key))
                            name=experiment.replay(model,part,records,work,index)
                            assert name==key+".npz"
                            save(js,dict(sha256=file_sha(work/name),rows=[records[i] for i in ids]))
                        artifacts.append(dict(path=key+".npz",role="native_field",retention="important"))
                        index+=1
                        flush()
                        print("native completed",index,frame,palette,flush=True)
                    subset=[records[q["case_id"]] for q in group]
                    drift=max(r["drift"] for r in subset)
                    error=float(np.quantile([r["source_error"] for r in subset],.95))
                    good=drift<=.20 and error<=.015 and all(r["same_first"] and r["restored"] for r in subset)
                    report["numeric"][frame+palette]=dict(drift=drift,p95=error,passed=good)
                    flush()
        finally:
            model.close()
    effects=experiment.classify(list(records.values()),report["numeric"])
    save(work/"specificity.json",effects)
    artifacts.append(dict(path="specificity.json",role="derived",retention="important"))
    report.update(state="completed",classified={s:dict(transfer=r["transfer"],shared=r["shared_all_four"],
        specific=[c for c,x in r["specific"].items() if x["passed"]]) for s,r in effects.items()})
    flush()


def collect():
    work,run,_,_,_=context()
    with ZipFile(work/"scripts.zip","x",compression=ZIP_DEFLATED) as bundle:
        for filename in files():
            bundle.write(ROOT/filename,filename)
    save(work/"conclusion.json",dict(run_id=run,state="initializing",behavior={},numeric={}))
    save(work/"artifacts.json",dict(schema="research_test_files.v1",files=[dict(path="scripts.zip",role="script",retention="core")]))
    failures={}
    while True:
        result=subprocess.run([sys.executable,"-B","-X","faulthandler","-u",str(ENTRY),"worker"])
        if result.returncode==0:
            return
        marker=work/"active-batch.json"
        key=read(marker)["key"] if marker.exists() else "startup"
        failures[key]=failures.get(key,0)+1
        save(work/"worker-exits.json",failures)
        print("worker exit",hex(result.returncode & 0xffffffff),key,failures[key],flush=True)
        if (result.returncode & 0xffffffff)!=0xc0000005 or failures[key]>=3 or sum(failures.values())>=8:
            raise RuntimeError("Worker failure persisted; original logs and completed batches retained")


if __name__=="__main__":
    {"prepare":prepare,"collect":collect,"worker":worker}[sys.argv[1]]()
