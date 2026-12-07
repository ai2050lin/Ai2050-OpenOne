"""Record Git, Phase identities and source artifacts used by the audit."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from deploy.storage_policy import checked_dir
out = checked_dir(root/"tests/gpt5/result/project_review_recheck_20261130")
def git(*args):
    return subprocess.check_output(["git","-c","safe.directory="+root.as_posix(),*args],cwd=root).decode("utf-8").splitlines()
def read(path):
    return json.loads((root/path).read_text(encoding="utf-8-sig"))

snapshot = {"checked":datetime.now().astimezone().isoformat(),"head":git("show","-s","--format=%H %aI %s","HEAD")[0],
            "tracking":git("rev-parse","origin/main")[0],
            "remote_main":git("ls-remote","origin","refs/heads/main")[0].split()[0]}
for mode in ("normal","all"):
    lines = git("status","--porcelain","--untracked-files="+mode)
    snapshot["status_"+mode]=dict(Counter(x[:2] for x in lines))
old=(root/"tests/glm5_temp/_v_git_status.txt").read_text(encoding="utf-8-sig",errors="replace").splitlines()
snapshot["prior_saved_status"] = dict(Counter(x[:2] for x in old if x[:2] in ("??"," M","M ")))
files = ["deploy/fleet_controls.py","deploy/fleet_admin.py","deploy/fleet_service.py",
         "deploy/data_catalog_service.py","deploy/project_status_service.py","deploy/distributed_service.py",
         "deploy/test_archive_client.py","shared/dist_protocol/test_archive.py","tools/memo_phase.py"]
snapshot["git_files"] = {f:{"present_in_head":bool(git("ls-tree","--name-only","HEAD","--",f)),
                            "worktree":git("status","--porcelain","--",f)} for f in files}
phases = defaultdict(list)
for f in ("research/glm5/docs/AGI_GLM5_MEMO.md","research/glm5/docs/AGI_GPT5_MEMO.md","research/gpt5/docs/AGI_GPT5_MEMO.md"):
    for i,line in enumerate((root/f).read_text(encoding="utf-8-sig").splitlines(),1):
        m=re.match(r"^## Phase (\d+):",line)
        if m and 3599<=int(m[1]):
            phases[m[1]].append({"title":line,"path":f,"line":i})
snapshot["phases_3600_3647_present"]=sum(str(n) in phases for n in range(3600,3648))
snapshot["phase_headings"]=phases
scripts = list((root/"tools").rglob("*.py"))
pattern = re.compile(r"test.archive|run_routine_test|archive_client|archive_state",re.I)
snapshot["tools_scan"]={"python_files":len(scripts),
                        "direct_references":[str(f.relative_to(root)) for f in scripts if pattern.search(f.read_text(encoding="utf-8-sig",errors="replace"))]}
p = "tests/gpt5/result/"
local = read(p+"qwen14_goodfire_early_v2/atlas-index.json")
snapshot["native_index"]={"blocks":len(local["blocks"]),"units":local["native_units"]}
rehearsal = read(p+"fleet_closed_rehearsal.json")
snapshot["previous_rehearsal"]={"pass":rehearsal["pass"],"p1":rehearsal["p1"],"scope":rehearsal["environment"],"completed":rehearsal["completed_at"]}
old_panel = read(p+"status_boundary_failure_v1/conclusion.json")
snapshot["old_panel"]={k:v for k,v in old_panel.items() if k!="frames"}
snapshot["new_panel"]=read(p+"role_permutation_switch_v1/measurement-readback.json")
snapshot["new_format"]=read(p+"routine-work/run-ss287sjf/conclusion.json")["frames"]
human = read(p+"colour_lab_site_capture_v1/same-colour-human-intake-review/case_results.json")
snapshot["human"]={"initial":len(human["review"]),"additional":len(human["additional_lexical_prospects"]),
                   "intake":human["pilot_intake"]}
dose = read(p+"c022_genus_layer_contribution_v1/native-execution/calibration/conclusion.json")
snapshot["dose"]={k:v for k,v in dose.items() if not isinstance(v,(list,dict))}
(out/"local-inventory.json").write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:snapshot[k] for k in ("checked","head","remote_main","status_normal","status_all","prior_saved_status","phases_3600_3647_present","native_index","tools_scan","dose")},ensure_ascii=False)[:1500])
