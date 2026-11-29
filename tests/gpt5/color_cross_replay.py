"""Audit newest cross-color measurements and expose them in the normal local 3D workspace."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tests/glm5"))
from phase3113_replay import VerifiedRuns, bind, read, save, serve, verify, workspace
from phase3116_replay import PendingLocalRuns
from deploy.workspace_study_replay import COLOR_CROSS
from shared.dist_protocol.test_archive import digest


def verified_effects(rows, summary, sites, details):
    """Check the published counts and means against the matched, restored case-level measurements."""
    cells=defaultdict(list)
    counts={site:Counter() for site in sites}
    examples={}
    for row in rows:
        panel=row["split"]+row["palette"]
        if not summary["numeric"].get(panel,{}).get("passed"):
            continue
        for site,arm in row["effects"].items():
            if not arm["matched"]:
                continue
            effect=arm["control"]-arm["edit"]
            cell=row["split"]+row["target"]+row["rival"]
            cells[site,cell].append((row["family_id"],effect))
            counts[site]["matched"]+=1
            counts[site]["changed_from_control"]+=arm["edit_token"]!=arm["control_token"]
            counts[site]["changes_from_clean"]+=arm["edit_token"]!=row["actual_token_id"]
            counts[site]["opposite_effect"]+=effect<0
            if effect<0 and site not in examples:
                examples[site]=dict(case=row["case_id"],target=row["target"],rival=row["rival"],
                    clean=row["clean"],edit=arm["edit"],control=arm["control"],restore=arm["restore"],
                    dose=arm["dose"],control_dose=arm["control_dose"])
    for site,info in details.items():
        for cell,saved in info["cells"].items():
            observations=cells[site,cell]
            families={family for family,_ in observations}
            assert len(families)==len(observations)==saved["n"]
            if observations:
                np.testing.assert_allclose(np.mean([v for _,v in observations]),saved["mean"],rtol=0,atol=1e-10)
            else:
                assert saved["mean"] is None
        assert summary["classified"][site]["transfer"]==info["transfer"]
        assert summary["classified"][site]["shared"]==(len(info["transfer"])==12)
        assert set(summary["classified"][site]["specific"])=={c for c,d in info["specific"].items() if d["passed"]}
    return {site:dict(totals=counts[site],opposite_example=examples.get(site)) for site in sites}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("review",type=Path)
    parser.add_argument("--serve",type=int)
    args=parser.parse_args()
    review=read(args.review)
    path=Path(review["scratch"]).resolve()
    plan=read(path/"protocol.json")
    summary=read(path/"conclusion.json")
    if (not path.is_relative_to(ROOT/"tests/gpt5/result/routine-work") or review["returncode"]!=0
            or plan["analysis"]["method_version"]!=COLOR_CROSS or summary["state"]!="completed"
            or summary["run_id"]!=review["server_run_id"] or read(args.review.parent/"preflight.json")["plan_sha256"]!=digest(plan)):
        raise ValueError("A completed registered cross-color run is required")
    rows=[json.loads(l) for l in (path/"case_results.jsonl").read_bytes().splitlines()]
    qs={q["case_id"]:q for q in map(json.loads,(path/"questions.jsonl").read_bytes().splitlines())}
    if len(qs)!=len(rows) or set(qs)!={r["case_id"] for r in rows}:
        raise ValueError("Incomplete cases")
    chosen=next((r for r in rows if r["palette"]=="绿黄" and r["effects"]),
                next(r for r in rows if r["palette"]=="绿黄"))
    sites=plan["analysis"]["selection"]["sites"]
    block,units=sites["B26/H36"]
    entry=("phase3122-cross-colors","红蓝绿黄的选源与 MLP 干预",str(path),chosen["case_id"],
           dict(layer=block+1,module="attn",index=units[0]))
    if review["archive_state"]=="server_verified":
        runs=VerifiedRuns([entry],phase=3122)
    else:
        runs=PendingLocalRuns(path,review,entry)
        runs.entries[entry[0]]["phase"]=3122
        workspace.observation=runs.observation
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    verify(runs)
    for row in rows:
        q=qs[row["case_id"]]
        if row["missing"]:
            assert not row["effects"] and not row.get("native_file")
            continue
        for arm in row["effects"].values():
            if row["restored"]:
                np.testing.assert_allclose(arm["restore"],row["clean"],atol=1e-5)
                assert arm["restore_token"]==row["actual_token_id"] or not row["same_first"]
        assert row["input"]==q["prompt"] and set(row["effects"])==set(sites)
    out=ROOT/"tests/gpt5/result/color_cross_14b_v1"
    details=read(path/"specificity.json")
    corroborated=verified_effects(rows,summary,sites,details)
    save(out/"replay-audit.json",dict(run=summary["run_id"],cases=len(rows),default=entry[3],
         missing=sum(bool(r["missing"]) for r in rows),archive=review["archive_state"],evidence=corroborated,
         free_errors=[r["case_id"] for r in rows if not r["free_correct"]]))
    if review["archive_state"]=="server_verified":
        save(out/"private-catalog.json",dict(schema="workspace_publication.v1",archives=list(runs.entries.values())))


if __name__=="__main__":
    main()
