"""Compare B39 write directions at one measured dose using archived, gated native states."""
import os
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").exists())
sys.path[:0] = [str(ROOT / "tests/glm5"), str(ROOT)]
import color_b39_draft_dose as dose
from shared.dist_protocol.mechanism_trace import GpuLease

ENTRY = ROOT / "tests/gpt5/b39_archived_dose.py"
OUT = ENTRY.parent / "result/color_b39_archived_dose_v1"
SOURCE = ROOT / "tests/glm5/result/routine/run-q93kvswx"
FRAMES = ("inspection", "dispatch")
read, save = dose.read, dose.save


def verified():
    review = read(SOURCE / "review.json")
    src = Path(review["scratch"])
    ack = read(src / "server-receipt.json")
    if (not ack["readback_verified"] or ack["archive_state"] != "server_verified"
            or ack["run_id"] != review["server_run_id"] or ack["plan_sha256"] != dose.digest(read(src / "protocol.json"))):
        raise ValueError("Source receipt does not match its original run")
    for item in ack["artifacts"]:
        if dose.file_sha(src / item["name"]) != item["sha256"]:
            raise ValueError("Changed source artifact: " + item["name"])
    return src, ack


def versions():
    return dose.versions() | {ENTRY.relative_to(ROOT).as_posix(): dose.file_sha(ENTRY)}


def prepare():
    src, ack = verified()
    original = read(src / "protocol.json")
    previously_frozen = read(dose.OUT / "plan.json")
    out = dose.checked_dir(OUT, 2 * 2**30, operation="归档 B39 状态的等剂量干预")
    shutil.copyfile(src / "questions.jsonl", out / "questions.jsonl")
    code = versions()
    selection = previously_frozen["analysis"]["selection"] | dict(
        frames=FRAMES, source_run=ack["run_id"], source_receipt=ack["receipt_sha256"], source_files=code,
        primary_dose_place="both archived paired panels", placement_selection="none; reuse previously gated families",
        exposure="pre-exposed native-size intervention outcomes; prespecified new matched-dose comparison; no new families",
        min_discovery_natural=None, per_frame=32,
        endpoint_gate="all host and donor G/U/A and achieved native doses must reproduce the exact original; base, each native arm and same-site control must reproduce full-vocabulary token and margin within 0.20")
    sha = dose.file_sha(ENTRY)
    plan = original | dict(title="B39 已过门原题的等剂量单元方向检验",
        objective="在已归档两套过门句式上核对相同写入剂量时十六个单元的方向是否仍优于一个。",
        principle="复用逐题 B39 注意力后残差和冻结供体，只在原读出位置重算末块。原生、改读、插值分开。",
        hypothesis="控制实际残差位移和同位点旋转后，16 对 1 的优势在两个插值面板均存在。",
        alternatives="原组优势源于位移总量、舍入或特定问法；天然样本可能不足。",
        criteria="沿用既有逐格行为门、四舍入实测剂量门及家族效应门。所有历史锚点原值复算后才评价；每面板至少12家族、覆盖两色且至少75%剂量合格，按家族等权的16对1净分差≥0.10且95%下界>0。首词效果另报。两插值面板均通过才支持这项有限主张。",
        dataset=original["dataset"] | dict(id="color-b39-archived-dose", exposure=selection["exposure"]),
        acquisition=original["acquisition"] | dict(entrypoint_sha256=sha, code_sha256=dose.digest(code),
             source_native_receipt=ack["receipt_sha256"], new_measurement="B39 post-addition same-dose 1/4/16 responses"),
        analysis=original["analysis"] | dict(selection=selection,code_sha256=dose.digest(code),scoring_sha256=dose.digest(selection)),
        entrypoint_sha256=sha)
    dose.validate_plan(plan)
    save(out / "plan.json",plan)
    print(dose.digest(plan))


def collect():
    from kv_bf_q14 import Engine
    path = Path(os.environ["AI2050_TEST_QUESTIONS"])
    work = Path(os.environ["AI2050_TEST_WORK_DIR"])
    plan, check, review = [read(path.parent / name) for name in ("protocol.json", "preflight.json", "review.json")]
    src, ack = verified()
    rules = plan["analysis"]["selection"]
    if (not review["server_run_id"] or check["plan_sha256"] != dose.digest(plan)
            or dose.file_sha(path) != plan["dataset"]["questions_file_sha256"] or rules["source_files"] != versions()
            or ack["receipt_sha256"] != rules["source_receipt"]):
        raise ValueError("Registration, material or frozen implementation has changed")
    dose.prior.checked_model_snapshot()
    questions = dose.previous.load_lines(path)
    records = {r["case_id"]:r for r in dose.previous.load_lines(src / "case_results.jsonl")}
    old = read(src / "conclusion.json")
    candidate = read(src / "candidate.json")
    if any(not old["numeric"][f]["passed"] or not old["behavior"][f]["passed"] for f in FRAMES):
        raise ValueError("Source behavior or reconstruction gate failed")
    run = review["server_run_id"]
    report = dict(run_id=run, state="started", candidate=candidate, candidate_sha256=dose.digest(candidate),
                  source=ack["run_id"], numeric=old["numeric"], behavior=old["behavior"],
                  effects={"diagnostic":old["effects"]["diagnostic"]}, common_dose={}, anchors={})
    artifacts = []
    for name,role in [("candidate.json","derived"),("diagnostic-attribution.npz","native_field"),
                      *[(f+"-b39.npz","native_field") for f in ("diagnostic",*FRAMES)]]:
        shutil.copyfile(src / name, work / name)
        artifacts.append(dict(path=name, role=role, retention="important"))
    with ZipFile(work / "research-scripts.zip","x",compression=ZIP_DEFLATED) as z:
        for name in versions():
            z.write(ROOT / name,name)
    artifacts.append(dict(path="research-scripts.zip",role="script",retention="core"))
    save(work / "artifacts.json",dict(schema="research_test_files.v1",files=artifacts))
    for row in records.values():
        row.update(reused_run_id=row["run_id"],run_id=run)
        if row["panel"] != "diagnostic":
            row["conditions"] = {}
    previous = {r["case_id"]:r for r in dose.previous.load_lines(src / "case_results.jsonl")}
    def flush():
        save(work / "conclusion.json",report)
        dose.prior.jsonl(work / "case_results.jsonl",records.values())
    flush()
    with GpuLease():
        model = Engine()
        try:
            with model.t.no_grad(), model.block(39) as layer:
                layer.boundary_rows = 4 * dose.late.PAD
                for frame in FRAMES:
                    now = time.monotonic()
                    local = [q for q in questions if q["panel"] == frame]
                    with np.load(src / (frame+"-b39.npz"),allow_pickle=False) as npz:
                        assert npz["case_ids"].tolist() == [q["case_id"] for q in local]
                        clean, routed = [model.t.from_numpy(npz[key]).view(model.t.bfloat16).cuda()
                                         for key in ("clean_post","route_post")]
                        comparisons = 0
                        drift = 0.
                        for i,q in enumerate(local):
                            row = records[q["case_id"]]
                            if i % 12 == 0:
                                dose.prior.progress(frame+" B39 同剂量原生重算",i,len(local),now,model)
                            for mode,anchor in previous[q["case_id"]]["conditions"].items():
                                a = clean[i:i+1]
                                partner = clean[[i^1]]
                                if mode == "natural":
                                    base, donor = a, partner
                                elif mode == "routed":
                                    base, donor = routed[i:i+1], a
                                elif mode == "paired":
                                    w = row["screen"]["weight"]
                                    base, donor = ((1-w)*a.float()+w*partner.float()).to(a.dtype), a
                                else:
                                    raise ValueError("Unexpected source condition")
                                new, fields = dose.dose_arms(model,layer,q,base,donor,candidate)
                                np.testing.assert_array_equal(fields,npz[f"{i}_{mode}"])
                                assert new["token"] == anchor["token"]
                                drift = max(drift,abs(new["base"]-anchor["base"]))
                                for k in dose.WIDTHS:
                                    x,y = new["arms"][f"top{k}"], anchor["arms"][f"top{k}"]
                                    assert x["token"] == y["token"] and x["control_token"] == y["control_token"]
                                    np.testing.assert_array_equal(x["dose"],y["dose"])
                                    drift = max(drift,abs(x["m"]-y["m"]),abs(x["control"]-y["control"]))
                                if drift > .20:
                                    raise ValueError("Numerical anchor failed")
                                row["conditions"][mode] = new
                                comparisons += 1
                    report["anchors"][frame] = dict(condition_cases=comparisons,max_margin_drift=drift)
                    rows = list(records.values())
                    report["effects"][frame] = {m:dose.study.effects(rows,frame,m) for m in ("paired","natural","routed")}
                    report["common_dose"][frame] = {m:dose.summarize([r for r in rows if r["panel"]==frame],m)
                                                  for m in ("paired","natural","routed")}
                    flush()
                report.update(state="completed",common_dose_gate=all(report["common_dose"][f]["paired"]["passed"] for f in FRAMES))
                flush()
        finally:
            model.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    else:
        raise SystemExit("expected prepare or collect")
