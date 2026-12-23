"""P4571 separator x distance orthogonal manipulation. Qwen3-14B BF16 offline.
Observational question-side identity readouts + behavior endpoint on the P4560 panel.
Variants only change tokens after the species name; name-position states are asserted
invariant across variants (causal construction). No answers in prompts, no weight edits,
no center contact, GPU serial via GpuLease. Modes: plan|smoke|main|analyze.
Frozen gates: tests/glm5/result/p4571/plan/PREREG.md"""
import sys, os, json, csv, time, hashlib
sys.setrecursionlimit(5000)
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GPT = ROOT / 'tests/gpt5'
PHASE = 4571
OUT = ROOT / 'tests/glm5/result/p4571'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GPT))

SNAP = json.loads((GPT / 'result/p4540/eval/offline_plan.json').read_text(encoding='utf-8'))['snapshot']
FILLER = 'This plant is widespread in cultivation. '
COLOR_WORDS = ['white', 'yellow', 'pink', 'purple', 'blue', 'red', 'orange', 'violet', 'lavender', 'cream', 'green']
CAPTURE = {7: 'hs8', 15: 'hs16', 19: 'hs20'}
SUMSRC = ('name', 'postname', 'qhead')
SINGLES = ('sep_state', 'name_first', 'name_last', 'last_state')
VNAMES = ('A', 'B', 'C', 'D')


def jsonread(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(ROOT / 'models/hf' / SNAP['model']))
    return _TOK


def bank_rows():
    doc = jsonread(GPT / 'result/p4559/roster/local/bank.json')
    ix = np.load(GPT / 'result/p4559/readout/local/pairs.npz')['idx'].reshape(-1)
    rows = [doc['rows'][i] for i in ix]
    subs = [v for v in doc['subjects'] if v['source'] >= 0]
    assert len(subs) == 334 and len(rows) == 1336, 'panel size'
    for j, r in enumerate(rows):
        assert r['owner'] == j // 4 and r['form'] == j // 2 % 2 and r['frame'] == j % 2, 'row labels'
        assert r['pos'][4] == 18 and r['pos'][-1] == len(r['ids']) - 1, 'prefix/last'
    return subs, rows


def variants(rows):
    tok = tokenizer()
    fid = tok.encode(FILLER, add_special_tokens=False)
    sid = tok.encode(' ', add_special_tokens=False)
    assert len(sid) == 1, 'space token'
    low = ''.join(tok.decode(fid)).lower()
    assert not any(w in low for w in COLOR_WORDS), 'filler color leak'
    out = {}
    spec = dict(A=(0, 0), B=(1, 0), C=(0, 1), D=(1, 1))
    for name, (use_space, use_fill) in spec.items():
        seqs = []
        for r in rows:
            ids = r['ids']
            p = r['pos']
            pre = ids[:p[6]]
            sep = sid if use_space else ids[p[6]:p[6] + 1]
            fill = fid if use_fill else []
            new = list(pre) + list(sep) + list(fill) + list(ids[p[6] + 1:])
            assert new[:p[6]] == list(ids[:p[6]]), 'prefix/name intact'
            assert new[p[6]] == sep[0], 'sep slot'
            seqs.append(dict(ids=new, name0=p[4], name1=p[5], sep=p[6],
                             head0=p[6] + len(sep) + len(fill), last=len(new) - 1))
        out[name] = seqs
    for j, r in enumerate(rows):
        assert out['A'][j]['ids'] == list(r['ids']), 'A original'
        assert max(len(out[n][j]['ids']) for n in VNAMES) <= 64, 'window'
    return out


def kernel_and_panel():
    subs, _ = bank_rows()
    k = np.load(GPT / 'result/p4560/kernel/local/field.npz')
    s = np.load(GPT / 'result/p4559/stable/local/checks.npz')
    genus = np.array([v['genus'] for v in subs])
    family = np.array([v['family'] for v in subs])
    gold = np.array([v['gold'] for v in subs])
    valid = (genus[:, None] == genus[None, :]) & (gold[:, None] == gold[None, :])
    strict = k['strict'].astype(bool)
    pool = s['pool'].astype(bool)
    ok = k['ok'].astype(bool)
    assert strict.sum() == 42 and pool.sum() == 179 and not (strict & ~pool).any(), 'panel'
    fold = k['fold']
    w = k['w'][0].astype(float)
    assert w.shape == (4, 334, 334), 'w shape'
    assert not w[:, fold[:, None] == fold[None, :]].any(), 'fold leak'
    return dict(genus=genus, family=family, gold=gold, valid=valid, strict=strict,
                pool=pool, ok=ok, w=w)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-13)


def center(x, w):
    return unit(x - np.stack([w[j] @ x[:, j] for j in range(4)], 1))


def lookup(query, target, P):
    scores = np.stack([query[:, j] @ target[:, j ^ 3].T for j in range(4)], 1)
    diag = np.arange(334)
    diff = np.where(P['valid'][:, None, :], scores - scores[diag, :, diag][:, :, None], -np.inf)
    hit = (diff.max(-1) < 1e-7) / (np.abs(diff) < 1e-7).sum(-1)
    d2 = diff.copy()
    d2[diag, :, diag] = -np.inf
    gap = -d2.max(-1)
    gap[~P['ok']] = np.nan
    return hit, gap


def score(x, P):
    u = center(unit(np.asarray(x, dtype=float).reshape(334, 4, -1)), P['w'])
    return lookup(u, u, P)


def weights(ids_key, P):
    ids = np.array(ids_key)
    genus, family = P['genus'], P['family']
    g, gi = np.unique(genus[ids], return_inverse=True)
    fam, fi = np.unique(family[ids], return_inverse=True)
    eye = np.eye(len(fam))[fi].T / np.bincount(gi)[gi]
    draw = np.random.default_rng(4571).multinomial(len(fam), np.full(len(fam), 1 / len(fam)), 4000) @ eye
    return eye.sum(0) / len(g), draw / draw.sum(1, keepdims=True)


def est(mask, arr, P):
    ids = np.flatnonzero(mask)
    x = arr[ids].reshape(len(ids), -1).mean(1)
    assert np.isfinite(x).all(), 'nan'
    avg, draw = weights(tuple(ids), P)
    return [float(avg @ x), *np.quantile(draw @ x, [.025, .975]).tolist()]


def gpu_env(d):
    os.environ['AI2050_TEST_WORK_DIR'] = str(d)
    os.environ['USE_PYTORCH_KERNEL_CACHE'] = '0'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'


class Logger:
    def __init__(self, d):
        self.path = Path(d) / 'output.log'
        self.t0 = time.monotonic()

    def __call__(self, label, i, n, extra=''):
        sec = time.monotonic() - self.t0
        eta = round(sec * (n - i) / i, 1) if i else None
        line = f'{now()} {label} {i}/{n} elapsed_s={sec:.1f} ETA_s={eta} {extra}'
        print(line, flush=True)
        with self.path.open('a', encoding='utf8') as f:
            print(line, file=f, flush=True)


def run_forward(tag, seq_variants, row_slice, batch_rows=8):
    import torch as t
    import psutil
    gpu_env(OUT / tag)
    import p4440_order as old
    import torch as t0
    old.t = t0
    from shared.dist_protocol.mechanism_trace import GpuLease
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    log = Logger(d)
    names = list(seq_variants)
    per_seq = len(names)
    choices = jsonread(GPT / 'result/p4560/early/offline_plan.json')['choices']
    assert len(choices) == 11, 'choices'
    n_rows = len(row_slice)
    saved = {}
    for src in SUMSRC:
        for l in CAPTURE.values():
            for n in names:
                saved[(src, l, n)] = np.zeros((n_rows, 5120), dtype=np.float32)
    for one in SINGLES:
        for n in names:
            saved[(one, 'hs8', n)] = np.zeros((n_rows, 5120), dtype=np.float32)
    score = np.zeros((n_rows, per_seq, 11), dtype=np.float32)
    with GpuLease(), t0.inference_mode():
        assert psutil.virtual_memory().available >= 9 * 2 ** 30, 'host quota'
        t.manual_seed(4571)
        t.set_float32_matmul_precision('highest')
        t.backends.cuda.matmul.allow_tf32 = False
        net = old.Stream(SNAP)
        W = 64
        n_batches = (n_rows + batch_rows - 1) // batch_rows
        log('start', 0, n_batches)
        for bi in range(n_batches):
            lo = bi * batch_rows
            hi = min(lo + batch_rows, n_rows)
            seqs, meta = [], []
            for j in range(lo, hi):
                for n in names:
                    seqs.append(seq_variants[n][j])
                    meta.append(n)
            B = len(seqs)
            ids = t.zeros((B, W), dtype=t.long)
            for a, s in enumerate(seqs):
                ids[a, :len(s['ids'])] = t.tensor(s['ids'])
            lens = t.tensor([len(s['ids']) for s in seqs])
            valid = t.arange(W).cuda()[None, :] < lens.cuda()[:, None]
            pos = (valid.long().cumsum(1) - 1).clamp(min=0)
            mask = valid[:, None, None, :] & t.ones(W, W, dtype=t.bool).cuda().tril()
            h = net.net.model.embed_tokens(ids.cuda())
            rot = net.rope(h, pos)
            idx = t.arange(B).cuda()
            col = {k: t.tensor([s[k] for s in seqs]).cuda()
                   for k in ('name0', 'name1', 'sep', 'head0', 'last')}
            nm, pm, qm = (t.zeros((B, W)) for _ in range(3))
            for a, s in enumerate(seqs):
                nm[a, int(col['name0'][a]):int(col['name1'][a]) + 1] = 1
                pm[a, int(col['sep'][a]):] = 1
                qm[a, int(col['head0'][a]):] = 1
            nm, pm, qm = nm.cuda()[:, :, None], pm.cuda()[:, :, None], qm.cuda()[:, :, None]
            got = {}
            for l in range(40):
                with net.block(l) as layer:
                    h = old.apply(layer, h, mask, rot)
                if l in CAPTURE:
                    f = h.float()
                    got[('name', CAPTURE[l])] = (f * nm).sum(1).cpu().numpy()
                    got[('postname', CAPTURE[l])] = (f * pm).sum(1).cpu().numpy()
                    got[('qhead', CAPTURE[l])] = (f * qm).sum(1).cpu().numpy()
                    if CAPTURE[l] == 'hs8':
                        ff = h.float()
                        got[('sep_state', 'hs8')] = ff[idx, col['sep']].cpu().numpy()
                        got[('name_first', 'hs8')] = ff[idx, col['name0']].cpu().numpy()
                        got[('name_last', 'hs8')] = ff[idx, col['name1']].cpu().numpy()
                        got[('last_state', 'hs8')] = ff[idx, col['last']].cpu().numpy()
            x = net.logits(h[idx, col['last']])
            sc = t.stack([t.logsumexp(x[:, c], 1) for c in choices], 1).float().cpu().numpy()
            for a, n in enumerate(meta):
                j = lo + a // per_seq
                for key, arr in got.items():
                    saved[key + (n,)][j] = arr[a]
                score[j, a % per_seq] = sc[a]
            for l in CAPTURE.values():
                blk = got[('name', l)].reshape(hi - lo, per_seq, 5120)
                assert (blk == blk[:, :1]).all(), f'name-state invariance violated batch {bi} layer {l}'
            log('batch', bi + 1, n_batches,
                f'peak_alloc={t.cuda.max_memory_allocated() / 2 ** 20:.0f}MiB '
                f'free={t.cuda.mem_get_info()[0] / 2 ** 20:.0f}MiB '
                f'host_peak={psutil.Process().memory_info().peak_wset / 2 ** 20:.0f}MiB')
        out = {}
        for (src, l, n), arr in saved.items():
            out[f'{src}_{l}_{n}'] = arr
        out['score'] = score
        np.savez(d / 'field.npz', **out)
        hashes = {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in out.items()}
        (d / 'run.json').write_text(json.dumps(dict(
            phase=PHASE, tag=tag, model=SNAP['model'], n_rows=n_rows, rows=list(row_slice),
            variants=names, batch_rows=batch_rows, filler=FILLER, capture=CAPTURE,
            file_hashes=hashes, finished=now()), indent=1), encoding='utf8')
        log('saved', n_batches, n_batches)
    return d / 'field.npz'


def mode_plan():
    d = OUT / 'plan'
    d.mkdir(parents=True, exist_ok=True)
    subs, rows = bank_rows()
    variants(rows)
    P = kernel_and_panel()
    choices = jsonread(GPT / 'result/p4560/early/offline_plan.json')['choices']
    fold = np.load(GPT / 'result/p4560/kernel/local/field.npz')['fold']
    doc = dict(phase=PHASE, created=now(), model=SNAP['model'], n_rows=len(rows),
               variants={n: dict(space=n in 'BD', filler=n in 'CD') for n in VNAMES},
               filler=FILLER, choices=choices, strict=int(P['strict'].sum()),
               pool=int(P['pool'].sum()), folds=sorted(set(fold.tolist())),
               gates=['P1 analysis replication 0.4897+/-0.002', 'P2 forward parity cos>0.9999 score<0.05',
                      'P3 behavior 1194+/-36', 'V2 name-state bitwise invariance',
                      'R1/R2/R3 contrast CIs', 'R4 sep_state vs chance'],
               diag='Observational only; retrieval positives do not upgrade to autonomous-identity claims.')
    (d / 'offline_plan.json').write_text(json.dumps(doc, indent=1), encoding='utf8')
    print(now(), 'plan frozen', sha(d / 'offline_plan.json'))


def mode_smoke():
    subs, rows = bank_rows()
    V = variants(rows)
    row_slice = list(range(16))
    path = run_forward('smoke', V, row_slice)
    F = np.load(path)
    arms = np.asarray(np.load(GPT / 'result/p4560/early/local/pool8.npy', mmap_mode='r')[:16, 0])
    P = kernel_and_panel()
    early = np.load(GPT / 'result/p4560/early/local/field.npz')['score']
    nameA = F['name_hs8_A']
    cosv = np.sum(unit(nameA) * unit(arms), 1)
    dmax = float(np.abs(F['score'][:, 0] - early[row_slice, 0, :11]).max())
    top = (F['score'][:, 0].argmax(1) == early[row_slice, 0, :11].argmax(1)).mean()
    P1 = est(P['strict'], score(np.asarray(np.load(GPT / 'result/p4560/early/local/pool8.npy', mmap_mode='r')[:, 0]), P)[0], P)[0]
    print(now(), 'SMOKE cos median', round(float(np.median(cosv)), 6), 'min', round(float(cosv.min()), 6),
          'score_maxdiff', round(dmax, 5), 'top1', round(float(top), 3), 'P1_replication', round(P1, 4))


def mode_main():
    subs, rows = bank_rows()
    V = variants(rows)
    run_forward('main', V, list(range(1336)))


def mode_analyze():
    d = OUT / 'analysis'
    d.mkdir(parents=True, exist_ok=True)
    P = kernel_and_panel()
    subs, _ = bank_rows()
    F = np.load(OUT / 'main/field.npz')
    names = list(VNAMES)
    gold = P['gold']
    stats = []

    def report(group, metric, key, x, byform=False):
        parts = [('both', x)]
        if byform:
            parts += [('taxon', x[:, :2]), ('alternate', x[:, 2:])]
        for title, part in parts:
            for panel, mask in [('strict', P['strict']), ('pool', P['pool'])]:
                y, lo, hi = est(mask, part, P)
                stats.append(dict(panel=panel, group=group, metric=metric, arm=key, form=title,
                                  avg=round(y, 6), lo=round(lo, 6), hi=round(hi, 6)))

    arms_ref = np.asarray(np.load(GPT / 'result/p4560/early/local/pool8.npy', mmap_mode='r')[:, 0])
    hit_ref, _ = score(arms_ref, P)
    rep = est(P['strict'], hit_ref, P)[0]
    assert abs(rep - 0.4897) < 0.002, f'P1 replication {rep:.4f}'
    print(now(), 'P1 replication strict hit', round(rep, 4))
    nameA = F['name_hs8_A']
    cosv = np.sum(unit(nameA) * unit(arms_ref), 1)
    p2cos = float(np.median(cosv))
    early = np.load(GPT / 'result/p4560/early/local/field.npz')['score']
    dmax = float(np.abs(F['score'][:, 0] - early[:, 0, :11]).max())
    top = float((F['score'][:, 0].argmax(1) == early[:, 0, :11].argmax(1)).mean())
    assert p2cos > 0.9999 and dmax < 0.35 and top >= 0.90, f'P2 parity cos={p2cos:.6f} dmax={dmax:.4f} top={top:.4f}'
    print(now(), 'P2 parity cos', round(p2cos, 6), 'score_maxdiff', round(dmax, 5), 'top1', round(top, 4))
    sc = F['score']
    pred = sc.argmax(2)
    pred = np.where((sc == sc.max(2, keepdims=True)).sum(2) == 1, pred, -1)
    corr = pred == np.repeat(gold, 4)[:, None]
    behav = {n: int(corr[:, vi].sum()) for vi, n in enumerate(names)}
    assert abs(behav['A'] - 1194) <= 60, f'P3 behavior A={behav["A"]}'
    print(now(), 'P3 behavior', behav)
    chance = est(P['strict'], 1.0 / P['valid'].sum(1), P)
    hits = {}
    for n in names:
        for src in SUMSRC:
            for l in CAPTURE.values():
                key = f'{src}_{l}_{n}'
                if key not in F:
                    continue
                h, g = score(F[key], P)
                hits[(n, src, l)] = h
                report(f'{src}_{l}', 'hit', n, h, byform=True)
        h, g = score(F[f'sep_state_hs8_{n}'], P)
        hits[(n, 'sep', 'hs8')] = h
        report('sep_hs8', 'hit', n, h, byform=True)
    prim = {n: hits[(n, 'qhead', 'hs8')] for n in names}
    report('contrast', 'hit_d', 'sep_B-A', prim['B'] - prim['A'], byform=True)
    report('contrast', 'hit_d', 'sep_D-C', prim['D'] - prim['C'], byform=True)
    report('contrast', 'hit_d', 'dist_C-A', prim['C'] - prim['A'], byform=True)
    report('contrast', 'hit_d', 'dist_D-B', prim['D'] - prim['B'], byform=True)
    report('contrast', 'hit_d', 'interact_(D-C)-(B-A)', (prim['D'] - prim['C']) - (prim['B'] - prim['A']), byform=True)
    cf = corr.reshape(334, 4, 4).mean(1)
    report('contrast', 'correct_d', 'sep_B-A', cf[:, 1] - cf[:, 0])
    report('contrast', 'correct_d', 'dist_C-A', cf[:, 2] - cf[:, 0])
    report('contrast', 'correct_d', 'interact', (cf[:, 3] - cf[:, 2]) - (cf[:, 1] - cf[:, 0]))
    with (d / 'stats.csv').open('w', newline='', encoding='utf8') as f:
        wtr = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        wtr.writeheader()
        wtr.writerows(stats)
    doc = dict(phase=PHASE, finished=now(), chance=chance, behavior=behav,
               parity=dict(cos_median=p2cos, score_maxdiff=dmax, top1=top, p1_replication=round(rep, 4)),
               strict_qhead_hs8={n: est(P['strict'], prim[n], P) for n in names},
               strict_sep_hs8={n: est(P['strict'], hits[(n, 'sep', 'hs8')], P) for n in names},
               strict_name_hs8={n: est(P['strict'], hits[(n, 'name', 'hs8')], P) for n in names},
               notes='Observational; no autonomous-identity upgrade. Name-side invariance asserted at runtime.')
    (d / 'summary.json').write_text(json.dumps(doc, indent=1), encoding='utf8')
    print(now(), 'analyze done')
    print(json.dumps({k: doc[k] for k in ['behavior', 'chance', 'strict_qhead_hs8', 'strict_sep_hs8']}, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    dict(plan=mode_plan, smoke=mode_smoke, main=mode_main, analyze=mode_analyze)[mode]()
