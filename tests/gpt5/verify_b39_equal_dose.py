"""Independently recalculate the prespecified family comparison from individual real interventions."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "tests/glm5"))
from color_b39_boundary import prior, previous, read, save

out = ROOT / "tests/gpt5/result/color_b39_archived_dose_v2"
review = read(Path(sys.argv[1]))
run = Path(review["scratch"])
report = read(run / "conclusion.json")
assert report["state"] == "completed" and review["returncode"] == 0
rows = previous.load_lines(run / "case_results.jsonl")
audit = {}
for frame, modes in report["common_dose"].items():
    audit[frame] = {}
    for mode, expected in modes.items():
        families = defaultdict(list)
        exceptions = []
        actual_doses = []
        controls = []
        for r in rows:
            if r["panel"] != frame or mode not in r["conditions"]:
                continue
            c = r["conditions"][mode]
            arms = c["arms"]
            target = c["common_dose"]
            measured = [x for k in (1,4,16) for x in arms[f"equal{k}"]["dose"]]
            if target < .01 or min(measured) < .9*target or max(measured) > 1.1*target or max(measured)>1.1*min(measured):
                continue
            sign = -1 if mode == "natural" else 1
            pairs = []
            for k in (1,16):
                v=arms[f"equal{k}"]
                pairs.append((sign*(v["m"]-v["control"]),sign*(int(v["token"] in r["answer_ids"])-int(v["control_token"] in r["answer_ids"]))))
            difference = np.subtract(pairs[1],pairs[0])
            families[r["family_id"]].append(difference)
            actual_doses.append(target)
            controls.append(max(measured)/min(measured))
            if difference[0]<=0 or (difference[0]>0 and difference[1]<=0) or mode=="natural":
                exceptions.append(dict(case=r["case_id"],difference=difference.tolist(),base=c["base"],
                    top1=arms["equal1"],top16=arms["equal16"],native16=arms["top16"]))
        assert len(families) == expected["matched_families"]
        result = dict(families=len(families), cases=sum(map(len,families.values())),counterexamples=exceptions)
        if families:
            a = np.stack([np.mean(v,axis=0) for v in families.values()])
            np.testing.assert_allclose(a.mean(0),[expected["increment"],expected["word_increment"]])
            result.update(increment=expected["increment"],word=expected["word_increment"],
                          dose_median=float(np.median(actual_doses)),largest_dose_ratio=max(controls))
        audit[frame][mode]=result
save(out / "paired-readback.json",dict(run=review["server_run_id"],panels=audit))
print({f: v["paired"]["families"] for f,v in audit.items()})
