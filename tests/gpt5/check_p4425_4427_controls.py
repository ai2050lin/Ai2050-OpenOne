"""CPU-only regression witnesses for the reviewed source snapshots.

Run from the project root with -B. No weights, captures or run data are loaded.
These fixtures demonstrate the original issues. Revisit them after any change.
"""
import ast
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
report = {"scope": "synthetic_only", "numpy": np.__version__, "scripts": {}}


def source(file, expected):
    path = ROOT / "tests" / "glm5" / file
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise RuntimeError(f"Review {path} before rerunning on a changed source.")
    report["scripts"][file] = digest
    return ast.parse(data, filename=file)


def evaluate(nodes, env):
    # Only the reviewed CPU computations, never the source module's entry point.
    env["np"] = np
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<fixture>", "exec"), env)


def check_roll():
    tree = source("p4425_part_interaction_deep.py",
                  "5a1074412eebcc6b792039e348d7fb45fe85abe406ab1d8a06091ec2b1ae770d")
    rows = np.arange(24).reshape(3, 8)
    shifts = np.array([1, 2, 3])
    env = {"r": {"R": rows}, "shifts": shifts}
    evaluate([n for n in ast.walk(tree) if isinstance(n, ast.Assign) and n.lineno == 275], env)
    actual = env["R_sh"]
    per_row = np.stack([np.roll(row, s) for row, s in zip(rows, shifts)])
    assert np.array_equal(actual, np.roll(rows, 6, axis=1))
    assert not np.array_equal(actual, per_row)
    report["p4425"] = {"requested_shifts": shifts.tolist(), "observed_common_shift": 6}


def check_bias():
    tree = source("p4426_selective_bind_edit.py",
                  "c3ba432ec6c43c53bb41b45249cf224646a92c5bdede866c1e18f84def8f8106")
    run = next(n for n in tree.body if getattr(n, "name", "") == "run_gpu")
    before = np.array([[0., 0., 3.], [2., 0., 0.]])
    ideal = np.array([[0., 0., 3.], [0., 2., 0.]])
    env = dict(CI={"red": 0, "yellow": 1, "green": 2}, m0=before,
               items=[dict(p_tgt="pulp", p_prot="skin", c1="green", c2="red", cstar="yellow")],
               qmeta=[(0, "skin"), (0, "pulp")], log=lambda *_: None,
               arms_logits={k: ideal for k in ("a1", "a1d2", "a1d4", "a2", "a3", "randd4", "a5")})
    evaluate([n for n in tree.body if getattr(n, "name", "") in ("cond_flip", "cond_keep")]
             + [n for n in run.body if 476 <= n.lineno <= 513], env)
    inc = env["m4"] - before
    gap = float(inc[1, 1] - inc[1, 0])
    assert np.all(inc[0] == 0) and gap == 2 * env["alpha"] == 8
    assert env["keepP"]["a1d4"][0] == env["keepP"]["a4d4"][0] == 1 and not env["sel"]
    report["p4426"] = dict(intended_margin=env["alpha"], actual_margin=gap,
                           perfect_candidate_passes_selection=bool(env["sel"]))


def check_rank():
    tree = source("p4427_families_heldout_comp.py",
                  "1b2d98239f8a998c010ff6cd0ab8ba601f8b924fdcf590daa5718854eab4285e")
    names = {"onehot_dropfirst", "build_design", "pair_features", "design_matrix",
             "fit_family", "all_kinds", "run", "j"}
    env = dict(log=lambda *_: None, PREREG_SHA="fixture", ANCHOR={"res": 0.}, TOL=2.,
               SLOTS=list("sepc"), DIMS=[3, 6, 3, 5], G_2ORD=.05, G_LOW=1.02)
    evaluate([n for n in tree.body if getattr(n, "name", "") in names or
              (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FAM_PAIRS")], env)
    rng = np.random.default_rng(4427)
    # The runner hardcodes a width of 4096. The original data anchor is inapplicable.
    data = rng.normal(size=(3, 6, 3, 5, 4096))
    env["load_H"] = lambda: data
    ranks = []
    original = env["fit_family"]

    def track(fam, *args):
        predict = original(fam, *args)

        def wrapped(kinds, **kw):
            if "rank_reduce" in kw:
                ranks.append(kw["rank_reduce"])
            return predict(kinds, **kw)
        return wrapped

    env["fit_family"] = track
    with patch.object(np.linalg, "svd", wraps=np.linalg.svd) as svd:
        result = env["run"](1, "synthetic", False)
        assert ranks == [{}, {}] and svd.call_count == 0
    assert len({result["rel_sse"][k] for k in ("F3", "F3r1", "F3r2")}) == 1
    report["p4427"] = {"rank_requests": ranks, "svd_calls": svd.call_count}


if __name__ == "__main__":
    check_roll()
    check_bias()
    check_rank()
    print(json.dumps(report, indent=2))
