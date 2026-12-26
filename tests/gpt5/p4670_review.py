"""Check P4669 reported rescue counts against the matched nameless control."""
from p4669_eval import B, P, ROOT, check_write, n, np, plant, read, sha, tasks, write

OUT = P / "p4670"
sources = {}


def checked(path):
    manifest = read(path.parent.parent / "final.json" if path.suffix == ".npz"
                    else path.parent / "final.json")["files"]
    relative = path.relative_to(ROOT)
    digest = sha(path)
    assert digest == manifest.get(relative.as_posix(), manifest.get(str(relative))), path
    sources[relative.as_posix()] = digest
    return path


def audit(tag):
    summary = read(checked(B / f"{tag}_summary.json"))
    rows = [i for i in np.flatnonzero(plant) if None not in tasks[i]["truth"][:2]]
    null, = [i for i, task in enumerate(tasks) if task["role"] == 2 and task["family"] == "null"]
    assert len(rows) == 40
    gold = np.array([tasks[i]["truth"][:2] for i in rows])[:, None, None, :]
    with np.load(checked(B / tag[0] / "scores.npz")) as saved:
        ids = saved["names"].tolist()
        scores = saved["b28"].reshape(len(ids), n, 2, 2, 2, 17)
        hits = scores[:, rows, ..., :11].argmax(-1) == gold
        baseline = scores[ids.index("natural"), null, ..., :11].argmax(-1) == gold
    original, mid, joint = (hits[ids.index(k)] for k in ("natural", "mid", "joint"))
    lost = original & ~mid
    saved = lost & joint
    for j in range(2):
        facts = summary["facts"]["28"]["plant2"][str(j)]
        assert facts["prior"] == baseline[..., j].sum()
        assert facts["lost"] == lost[..., j].sum()
        assert facts["joint"][0] == saved[..., j].sum()

    def counts(mask):
        return [int(mask.sum()), int(mask.any(axis=(1, 2, 3)).sum())]

    groups = {}
    task, = [i for i in rows if tasks[i]["name"] == "Umbellularia californica"]
    groups["example"] = {arm: int(scores[ids.index(arm), task, 0, 1, 0, :11].argmax())
                         for arm in ("natural", "mid", "joint", "shuffle0", "shuffle1",
                                     "shuffle2", "matchedBroad", "matchedActive")}
    groups["example"]["unknown"] = int(scores[ids.index("natural"), null, 0, 1, 0, :11].argmax())
    groups["example"]["all_flower"] = scores[ids.index("natural"), task, :, :, 0, :11].argmax(-1).tolist()
    for key, mask in [("unknown_correct", baseline), ("unknown_wrong", ~baseline)]:
        groups[key] = {label: counts(value & mask) for label, value in
                       [("total", mask), ("original", original), ("lost", lost),
                        ("saved", saved), ("harmed", original & mid & ~joint)]}
        groups[key]["saved_per_attribute"] = (saved & mask).sum(axis=(0, 1, 2)).tolist()
        groups[key]["random_saved"] = [counts(lost & mask & hits[ids.index(f"shuffle{i}")])[0]
                                       for i in range(3)]
    groups["mid"] = [summary["at"][k]["rescue"]["plant2"]["mid"] for k in ("20","28","34")]
    groups["position"] = [read(checked(P / f"p4664/{tag}_report.json"))["usual"]["groups"][k][0]
                          for k in ("16", "8", "31")]
    groups["pair_accuracy"] = read(checked(B / f"{tag}_check.json"))["pairs"]["plant2"]
    return groups, original & ~baseline, lost & ~baseline, saved & ~baseline


if __name__ == "__main__":
    check_write(OUT, 16 << 20)
    OUT.mkdir(exist_ok=True)
    checked(B / "tasks.json")
    qwen, qgood, qlost, qsaved = audit("qwen")
    glm, ggood, glost, gsaved = audit("glm")
    common = qgood & ggood
    both = qsaved & gsaved
    rows = [i for i in np.flatnonzero(plant) if None not in tasks[i]["truth"][:2]]
    matches = []
    for ix in np.argwhere(common):
        i, frame, order, focus = map(int, ix)
        flags = [bool(x[tuple(ix)]) for x in (qlost, glost, qsaved, gsaved)]
        matches.append(dict(task=int(rows[i]), name=tasks[rows[i]]["name"], frame=frame,
                            order=order, focus=focus, lost=flags[:2], saved=flags[2:]))
    report = dict(qwen=qwen, glm=glm, sources=sources,
                  matches=matches, both_lost=int((qlost & glost).sum()),
                  common=[int(common.sum()), int(common.any((1, 2, 3)).sum())],
                  both_saved=[int(both.sum()), int(both.any((1, 2, 3)).sum())])
    write(OUT / "review.json", report)
    print(report["common"], report["both_lost"], report["both_saved"])
    print(*matches, sep="\n")
