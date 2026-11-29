"""Join the verified G/U predictions to their exact source case and B39 read position."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/glm5"), str(ROOT)]
from phase3113_replay import VerifiedRuns, bind, read, save, serve, verify, workspace
from shared.dist_protocol.test_archive import digest, file_sha

OUT = ROOT / "tests/gpt5/result/color_b39_factor_prediction_v1"


def attach():
    state = read(OUT / "closeout.json")
    path = Path(state["path"])
    plan = read(path / "protocol.json")
    ack = read(path / "server-receipt.json")
    assert ack["run_id"] == state["run_id"] and ack["archive_state"] == "server_verified"
    assert ack["readback_verified"] and ack["plan_sha256"] == digest(plan)
    assert ack["receipt_sha256"] == state["receipt"]
    for artifact in ack["artifacts"]:
        assert file_sha(path / artifact["name"]) == artifact["sha256"]
    source = read(ROOT / "tests/glm5/result/routine/run-5ptci2yp/review.json")
    origin = Path(source["scratch"])
    assert source["server_run_id"] == plan["analysis"]["selection"]["source"]
    assert read(origin / "server-receipt.json")["receipt_sha256"] == read(path / "reproducibility.json")["source_receipt"]
    case = state["result"]["panels"]["ledger"]["paired"]["counter"]
    entry = ("b39-factor-prediction", "B39 门控与值投影的联合预测", str(origin), case,
             dict(layer=40, module="mlp", index=read(origin / "candidate.json")["units"][0]))
    runs = VerifiedRuns([entry], phase=3120)
    bind(runs)
    rows = {r["case_id"]: r for r in map(json.loads, (origin / "case_results.jsonl").read_bytes().splitlines())}
    new = {r["case_id"]: r for r in map(json.loads, (path / "case_results.jsonl").read_bytes().splitlines())}
    assert rows.keys() == new.keys()
    for key, row in new.items():
        native = rows[key]
        assert row["run_id"] == ack["run_id"] and row["family_id"] == native["family_id"]
        assert row["predictions"].keys() == native["conditions"].keys()
        for mode, result in row["predictions"].items():
            c = native["conditions"][mode]
            g, u, joint = [c["arms"][k]["m"] for k in ("gate16", "up16", "top16")]
            assert result["actual"] == joint
            assert result["prediction"] == dict(add=g+u-c["base"], gate=g, up=u, unchanged=c["base"])
            assert result["errors"] == {k:(v-joint)**2 for k, v in result["prediction"].items()}
    # Equal family weight also when one family contributes both color swaps.
    for frame, modes in state["result"]["panels"].items():
        for mode, summary in modes.items():
            eligible = [r for r in new.values() if r["frame"] == frame and mode in r["predictions"]]
            families = {r["family_id"] for r in eligible}
            assert len(families) == summary["families"] and len(eligible) == summary["n"]
            for name, expected in summary.get("mse", {}).items():
                all_means = [np.mean([r["predictions"][mode]["errors"][name] for r in eligible
                                      if r["family_id"] == family]) for family in families]
                np.testing.assert_allclose(np.mean(all_means), expected)

    original = workspace.observation

    def observed(identity, visibility, revision="", selection=None, case_id=""):
        item = original(identity, visibility, revision, selection, case_id)
        prediction = new[item["caseId"]]
        item["study"]["factorPrediction"] = dict(run=ack["run_id"], receipt=ack["receipt_sha256"],
                                                  conditions=prediction["predictions"])
        return item

    workspace.observation = observed
    return runs, entry, len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--serve", type=int)
    args = cli.parse_args()
    runs, entry, count = attach()
    if args.serve:
        serve(runs, args.serve)
    else:
        verify(runs)
        item = workspace.manifest(entry[0], "private", case_id=entry[3])
        save(OUT / "verified-3d.json", dict(cases=count, case=entry[3], factor=item["study"]["factorPrediction"],
                                           position=item["rows"][0]["position"], token=item["rows"][0]["tokenId"]))
