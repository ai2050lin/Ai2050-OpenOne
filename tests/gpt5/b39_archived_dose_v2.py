"""Reproduce the historical 18-arm CUDA norm geometry before scaling B39 writes."""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").is_file())
sys.path.insert(0, str(ROOT / "tests/gpt5"))
import b39_archived_dose as runner

SOURCE_ENTRY = runner.ENTRY
ENTRY = SOURCE_ENTRY.with_name("b39_archived_dose_v2.py")
dose = runner.dose


def versions():
    return dose.versions() | {p.relative_to(ROOT).as_posix(): dose.file_sha(p) for p in (SOURCE_ENTRY, ENTRY)}


def measure(model, layer, row, base, donor, candidate):
    t = model.t
    study = dose.study
    g,u,a,_,host = study.endpoint(layer,base)
    gd,ud,ad,_,_ = study.endpoint(layer,donor)
    units = candidate["units"]
    native = []
    for k in dose.WIDTHS:
        edited = a.clone()
        edited[:,units[:k]] = ad[:,units[:k]]
        native.append(edited)
    writes = base + study.down(layer,t.cat(native))

    def norm3(delta):
        # In the archived 18-arm run the whole-MLP arm was row 0; top1/4/16 were rows 1..3.
        padded = delta.new_zeros((18,delta.shape[1]))
        padded[1:4] = delta
        return padded.norm(dim=-1)[1:4]

    shifts = writes.float()-host.float()
    sizes = norm3(shifts)
    target = sizes.min()
    scaled = (host.float()+shifts*(target/sizes.clamp_min(1e-12))[:,None]).to(host.dtype)
    values = t.cat([writes,scaled])
    shift = values.float()-host.float()
    control = dose.source.rotated(host,shift)
    control_shift = control.float()-host.float()
    actual = t.cat([norm3(v) for v in shift.split(3)])
    control_sizes = t.cat([norm3(v) for v in control_shift.split(3)])
    measures = study.cpu(t.stack((actual,control_sizes),1))
    scores, tokens = study.scores(model,row,t.cat([host,values,control]))
    arms = {}
    for i,name in enumerate([f"{p}{k}" for p in ("top","equal") for k in dose.WIDTHS]):
        arms[name] = dict(m=float(scores[i+1]),control=float(scores[i+7]),token=tokens[i+1],
                          control_token=tokens[i+7],dose=measures[i].tolist())
    fields = study.cpu(t.stack([v[0,units] for v in (g,u,a,gd,ud,ad)]))
    return dict(base=float(scores[0]),token=tokens[0],arms=arms,common_dose=float(target)),fields


if __name__ == "__main__":
    runner.ENTRY = ENTRY
    runner.OUT = ENTRY.parent / "result/color_b39_archived_dose_v2"
    runner.versions = versions
    if sys.argv[1:] == ["prepare"]:
        runner.prepare()
        path = runner.OUT / "plan.json"
        plan = runner.read(path)
        plan["dataset"]["revision"] = "2"
        plan["principle"] += " 数值校准只改为复现历史18行归约形状，实测与对照仍要求按既有门通过。"
        dose.validate_plan(plan)
        runner.save(path,plan)
        print("v2 frozen",dose.digest(plan))
    elif sys.argv[1:] == ["collect"]:
        dose.dose_arms = measure
        runner.collect()
    else:
        raise SystemExit("expected prepare or collect")
