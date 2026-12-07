"""Verify published counts against immutable inputs, preserving the original audit outputs."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from tests.glm5 import verify_status_panel_independent as second
from tools import archive_backlog as backlog

out = checked_dir(ROOT/"tests/gpt5/result/phase3653_audit_20261130", 20*2**20)
second.OUT_DIR = out
assert second.main() == 0
def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
def dump(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
def git(*args):
    return subprocess.check_output(["git","-c","safe.directory="+ROOT.as_posix(),*args], cwd=ROOT)

w=ROOT/"tests/gpt5/result/routine-work/run-ss287sjf"
questions=rows(w/"questions.jsonl")
answers=rows(w/"case_results.jsonl")
receipt=js(w/"server-receipt.json")
artifacts={a["name"]:a for a in receipt["artifacts"]}
hashes={}
for name in ["questions.jsonl","case_results.jsonl","predictions.private.jsonl","conclusion.json"]:
    sha=hashlib.sha256((w/name).read_bytes()).hexdigest()
    hashes[name] = sha == artifacts[name]["sha256"]
assert all(hashes.values())
cases = {r["case_id"]:r for r in answers}
assert len(cases)==len(answers)==len(questions)==len({q["case_id"] for q in questions})==864
paired=defaultdict(dict)
balance=defaultdict(Counter)
for q in questions:
    roles=dict(zip("TCN",q["role_colors"],strict=True))
    keys=dict(zip("TCN",q["role_keys"],strict=True))
    assert len(set(roles.values()))==len(set(keys.values()))==3
    for pos,role in enumerate(q["record_order"],1):
        balance["key_role"][keys[role]+"/"+role]+=1
        balance["position_role"][str(pos)+"/"+role]+=1
        balance["position_color"][str(pos)+"/"+roles[role]]+=1
        balance["key_color_role"][keys[role]+"/"+roles[role]+"/"+role]+=1
    assert q["status"] not in paired[q["pair_id"]]
    paired[q["pair_id"]][q["status"]]=q
assert len(paired)==432
totals=defaultdict(Counter)
groups=defaultdict(Counter)
for states in paired.values():
    q,other=states["生效"],states["失效"]
    assert all(q[k]==other[k] for k in ("frame","role_colors","family","instruction","role_keys","record_order"))
    cur,bak,_=q["role_colors"]
    a,b=(cases[t["case_id"]] for t in (q,other))
    if not (a["ended"] and b["ended"]): continue
    on,off=a["answer"].strip(),b["answer"].strip()
    if on not in {"绿","蓝","黄"} or off not in {"绿","蓝","黄"}:continue
    counts=dict(valid=1,off_backup=int(off==bak),switch=int(on!=off),switch_to_backup=int(on!=off and off==bak),
                rule_switch=int(on==cur and off==bak),switch_to_green=int(on!=off and off=="绿"),
                stay_green=int(on==off=="绿"),switch_from_green=int(on!=off and on=="绿"))
    f=q["frame"]
    totals[f].update(counts)
    for group in (("backup_green" if bak=="绿" else "backup_not_green"),
                  ("current_green" if cur=="绿" else ("non_green_to_green" if bak=="绿" else "non_green_to_non_green"))):
        groups[f+"/"+group].update(counts)

ledger=js(ROOT/"data/rules/ledger.json")
old=git("show","a030f94ed^:data/rules/ledger.json")
before=json.loads(old.decode("utf-8-sig"))
current_status=git("status","--porcelain","--untracked-files=normal").decode().splitlines()
src=ROOT/"tests/glm5_temp/test_archive_backlog_20261130"
rule_ids=[r["id"] for r in ledger["rules"]]
gitproof={"head":git("rev-parse","HEAD").decode().strip(),
          "status":dict(Counter(x[:2] for x in current_status)),
          "submission_files":git("diff","--name-only","a030f94ed^","a030f94ed").decode().splitlines(),
          "freeze_code_in_head":bool(git("ls-tree","--name-only","HEAD","--","tests/gpt5/balanced_status_panel.py")),
          "memo_phases_added_in_commit":[x[:135] for x in git("diff","--unified=0","a030f94ed^","a030f94ed","--",
              "research/glm5/docs/AGI_GPT5_MEMO.md","research/gpt5/docs/AGI_GPT5_MEMO.md").decode().splitlines()
                                      if x.startswith("+## Phase 364")]}
report={"at":datetime.now().astimezone().isoformat(),"hashes_vs_panel_receipt":hashes,"totals":totals,"groups":groups,
        "balance_864_questions":balance, "git":gitproof,"local_ledger":{"size":len(rule_ids),"version":ledger["version"],
            "old_rows_equal":before["rules"]==ledger["rules"][:len(before["rules"])],
            "backup_bytes_equal_git":(ROOT/"data/rules/ledger.json.bak_pre_q14_20261130").read_bytes()==old,
            "unique_ids":len(rule_ids)==len(set(rule_ids)),"new_ids":rule_ids[-5:]},
        "historical_temp":{"dirs":sum(p.is_dir() for p in src.iterdir()),"bytes":sum(p.stat().st_size for p in src.rglob("*") if p.is_file())}}
plan=backlog.plan(2*2**30)
dump("current-plan.json",plan)
report["current_backlog"]=dict(Counter(r["class"] for r in plan))
report["oversize"]=[]
for r in plan:
    if r["class"]!="oversize": continue
    manifest=Path(r["manifest"])
    entries=r.get("rebuilt_files") or js(manifest)["files"]
    keep=skip=0
    for e in entries:
        if e["retention"]=="scratch":continue
        size=(manifest.parent/e["path"]).stat().st_size
        if size<=backlog.SMALL or e["role"] in backlog.CORE_ROLES: keep+=size
        else:skip+=size
    report["oversize"].append({"record":r["record"],"keep_bytes":keep,"defer_bytes":skip})
dump("local.json",report)
print("Totals",dict(totals))
print("Green subsets", {k:dict(v) for k,v in groups.items() if "non_green_to" in k})
print("Ledger",report["local_ledger"],"plan",report["current_backlog"],"large",report["oversize"])
