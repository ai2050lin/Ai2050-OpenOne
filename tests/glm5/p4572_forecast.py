"""P4572 forecast gate main body. Qwen3-14B BF16 offline.
Freeze NEW species (P4534 eval pool minus bank, metadata-only selection) + NEW prompt
template. Train name->color predictors on bank 334 species (frozen P4560/P4571 reads,
zero GPU), blind-test on new species under a new template. Predictors see ONLY the name
(static embedding rows). Baselines: char-trigram (word-form), genus mean (genus prior),
last-token embedding. Gates: genus-clustered bootstrap lower>0 + within-genus rotation
permutation p<0.05. Targets: 11-color behavior score (Y1) + name_hs8 logit-lens (Y2).
Modes: plan|smoke|main|analyze. PREREG: tests/glm5/result/p4572/plan/PREREG.md"""
import sys, os, json, csv, time, hashlib
sys.setrecursionlimit(5000)
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GPT = ROOT / 'tests/gpt5'
PHASE = 4572
OUT = ROOT / 'tests/glm5/result/p4572'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GPT))

SNAP = json.loads((GPT / 'result/p4540/eval/offline_plan.json').read_text(encoding='utf-8'))['snapshot']
CHOICES = json.loads((GPT / 'result/p4560/early/offline_plan.json').read_text(encoding='utf-8'))['choices']
assert len(CHOICES) == 11
PANEL = GPT / 'result/p4534/pairs/local/panel.npz'
QUESTIONS = GPT / 'result/p4531/material/local/questions.json'
BANK_FIELD = ROOT / 'tests/glm5/result/p4571/main/field.npz'
PRE_TEXT = 'Regional flora record.\nPlant: '
POST_TEXT = '\nTypical flower color: "'
COLOR_WORDS = ['white', 'yellow', 'pink', 'purple', 'blue', 'red', 'orange', 'violet', 'lavender', 'cream', 'green']
CAPTURE = {7: 'hs8', 15: 'hs16', 19: 'hs20'}
TRI_BUCKETS = 4096
MAX_TEST = 240
SEED = 4572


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


def tri(v):
    import re
    s = re.sub('[^a-z]', '', v.lower())
    return {s[j:j + 3] for j in range(len(s) - 2)}


def bank_rows():
    doc = jsonread(GPT / 'result/p4559/roster/local/bank.json')
    ix = np.load(GPT / 'result/p4559/readout/local/pairs.npz')['idx'].reshape(-1)
    rows = [doc['rows'][i] for i in ix]
    subs = [v for v in doc['subjects'] if v['source'] >= 0]
    assert len(subs) == 334 and len(rows) == 1336, 'panel size'
    for j, r in enumerate(rows):
        assert r['owner'] == j // 4 and r['form'] == j // 2 % 2 and r['frame'] == j % 2, 'row labels'
    # name span identical across the two frames of the same (subject, form)
    for s in range(334):
        for f in range(2):
            a = rows[4 * s + 2 * f]['ids'][rows[4 * s + 2 * f]['pos'][4]:rows[4 * s + 2 * f]['pos'][5] + 1]
            b = rows[4 * s + 2 * f + 1]['ids'][rows[4 * s + 2 * f + 1]['pos'][4]:rows[4 * s + 2 * f + 1]['pos'][5] + 1]
            assert a == b, 'name span frame mismatch'
    return subs, rows


def pool_meta():
    m = dict(np.load(PANEL))
    q = jsonread(QUESTIONS)
    ev = m['scope_same'].astype(bool) | m['scope_primary'].astype(bool)
    subjects = np.unique(m['pair'][ev])
    assert len(subjects) == 943, 'eval pool'
    return m, q, subjects


def name_span(q, u_row):
    e = q[int(u_row)]
    return e['ids'][e['start']:e['pos'][0] + 1]


def select_cases():
    """Metadata-only selection of blind-test species. Returns list of case dicts."""
    m, q, subjects = pool_meta()
    subs, _ = bank_rows()
    bank_codes = {v['code'] for v in subs}
    bank_gen = {}
    for v in subs:
        bank_gen.setdefault(v['genus'], []).append(v)
    tok = tokenizer()
    pre_ids = tok.encode(PRE_TEXT, add_special_tokens=False)
    post_ids = tok.encode(POST_TEXT, add_special_tokens=False)
    assert tok.decode(pre_ids).endswith(': ') and tok.decode(pre_ids[-1:]) == ' ', 'pre tail'
    cand = {}
    for s in subjects:
        s = int(s)
        code = q[int(m['U'][s, 0, 0])]['code']
        if code in bank_codes:
            continue
        genus = str(m['gen'][s])
        if genus not in bank_gen or len(bank_gen[genus]) < 2:
            continue
        gold = int(m['gold'][s])
        if not 0 <= gold <= 10:
            continue
        spans = [name_span(q, m['U'][s, r, 0]) for r in range(2)]
        texts = [tok.decode(x) for x in spans]
        if any(len(x) > 40 for x in spans):
            continue
        if any(w in t.lower() for t in texts for w in COLOR_WORDS):
            continue
        if tri(texts[0]) & tri(texts[1]):
            continue
        for qv in range(2):
            e = q[int(m['U'][s, qv, 0])]
            ids = list(pre_ids) + list(spans[qv]) + list(post_ids)
            assert len(ids) <= 64, 'window'
        cand[s] = dict(subject=s, code=code, genus=genus, family=str(m['family'][s]),
                       gold=gold, spans=spans, texts=texts)
    # identity collision within genus: same token span set
    drop = set()
    seen = {}
    for s, v in cand.items():
        key = (v['genus'], tuple(sorted(min(x) for x in [v['spans'][0], v['spans'][1]])))
        key = (v['genus'], tuple(v['spans'][0]), tuple(v['spans'][1]))
        if key in seen:
            drop.add(max(s, seen[key]))
        else:
            seen[key] = s
    for s in drop:
        cand.pop(s)
    # balance genera up to MAX_TEST (round-robin by genus, seed 4572)
    by_gen = {}
    for s in sorted(cand):
        by_gen.setdefault(cand[s]['genus'], []).append(s)
    chosen = []
    if len(cand) > MAX_TEST:
        rng = np.random.default_rng(SEED)
        order = {g: rng.permutation(v).tolist() for g, v in by_gen.items()}
        while len(chosen) < MAX_TEST:
            for g in sorted(by_gen):
                if order[g]:
                    chosen.append(order[g].pop())
                    if len(chosen) == MAX_TEST:
                        break
    else:
        chosen = sorted(cand)
    out = []
    for s in chosen:
        v = cand[s]
        for f, (sp, tx) in enumerate(zip(v['spans'], v['texts'])):
            ids = list(pre_ids) + list(sp) + list(post_ids)
            out.append(dict(subject=s, code=v['code'], genus=v['genus'], family=v['family'],
                            gold=v['gold'], form=f, form_name='taxon' if f == 0 else 'alias',
                            ids=ids, name0=len(pre_ids), name1=len(pre_ids) + len(sp) - 1,
                            last=len(ids) - 1, name_text=tx))
    return out, dict(pool_new=len(cand), genera=len(by_gen), chosen=len(chosen))


def embed_table(want_ids):
    """Read rows of model.embed_tokens.weight (shard 1) for the given token ids."""
    from safetensors import safe_open
    want = sorted(set(int(x) for x in want_ids))
    out = np.zeros((len(want), 5120), dtype=np.float32)
    pos = {t: i for i, t in enumerate(want)}
    shard = ROOT / 'models/hf' / SNAP['model'] / 'model-00001-of-00008.safetensors'
    with safe_open(str(shard), framework='pt') as f:
        sl = f.get_slice('model.embed_tokens.weight')
        V = sl.get_shape()[0]
        assert V == 151936, 'vocab'
        step = 8192
        for lo in range(0, V, step):
            hi = min(lo + step, V)
            inside = [t for t in want if lo <= t < hi]
            if not inside:
                continue
            blk = sl[lo:hi].float().numpy()
            for t in inside:
                out[pos[t]] = blk[t - lo]
            del blk
    return want, out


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


def gpu_env(d):
    os.environ['AI2050_TEST_WORK_DIR'] = str(d)
    os.environ['USE_PYTORCH_KERNEL_CACHE'] = '0'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'


def run_forward(tag, cases, batch_species=8):
    import torch as t
    import psutil
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    gpu_env(d)
    import p4440_order as old
    import torch as t0
    old.t = t0
    from shared.dist_protocol.mechanism_trace import GpuLease
    log = Logger(d)
    n = len(cases) // 2
    assert len(cases) == 2 * n, 'two forms per species'
    hs = {l: np.zeros((n, 2, 5120), dtype=np.float32) for l in CAPTURE.values()}
    score = np.zeros((n, 2, 11), dtype=np.float32)
    with GpuLease(), t0.inference_mode():
        assert psutil.virtual_memory().available >= 9 * 2 ** 30, 'host quota'
        t.manual_seed(SEED)
        t.set_float32_matmul_precision('highest')
        t.backends.cuda.matmul.allow_tf32 = False
        net = old.Stream(SNAP)
        W = 64
        nb = (n + batch_species - 1) // batch_species
        log('start', 0, nb)
        for bi in range(nb):
            lo, hi = bi * batch_species, min((bi + 1) * batch_species, n)
            seqs, where = [], []
            for j in range(lo, hi):
                for f in range(2):
                    c = cases[2 * j + f]
                    assert c['form'] == f and c['subject'] == cases[2 * j]['subject'], 'case order'
                    seqs.append(c)
                    where.append((j, f))
            B = len(seqs)
            ids = t.zeros((B, W), dtype=t.long)
            for a, c in enumerate(seqs):
                ids[a, :len(c['ids'])] = t.tensor(c['ids'])
            lens = t.tensor([len(c['ids']) for c in seqs])
            valid = t.arange(W).cuda()[None, :] < lens.cuda()[:, None]
            pos = (valid.long().cumsum(1) - 1).clamp(min=0)
            mask = valid[:, None, None, :] & t.ones(W, W, dtype=t.bool).cuda().tril()
            h = net.net.model.embed_tokens(ids.cuda())
            rot = net.rope(h, pos)
            idx = t.arange(B).cuda()
            nm = t.zeros((B, W))
            for a, c in enumerate(seqs):
                nm[a, c['name0']:c['name1'] + 1] = 1
                assert c['last'] == len(c['ids']) - 1, 'last col'
            nm = nm.cuda()[:, :, None]
            lastcol = t.tensor([c['last'] for c in seqs]).cuda()
            got = {}
            for l in range(40):
                with net.block(l) as layer:
                    h = old.apply(layer, h, mask, rot)
                if l in CAPTURE:
                    f32 = h.float()
                    got[CAPTURE[l]] = (f32 * nm).sum(1).cpu().numpy()
            x = net.logits(h[idx, lastcol])
            sc = t.stack([t.logsumexp(x[:, c], 1) for c in CHOICES], 1).float().cpu().numpy()
            for a, (j, f) in enumerate(where):
                for l, arr in got.items():
                    hs[l][j, f] = arr[a]
                score[j, f] = sc[a]
            assert np.isfinite(score[lo:hi]).all(), 'finite scores'
            log('batch', bi + 1, nb,
                f'peak_alloc={t.cuda.max_memory_allocated() / 2 ** 20:.0f}MiB '
                f'free={t.cuda.mem_get_info()[0] / 2 ** 20:.0f}MiB '
                f'host_peak={psutil.Process().memory_info().peak_wset / 2 ** 20:.0f}MiB')
        out = {f'name_{l}': v for l, v in hs.items()}
        out['score'] = score
        np.savez(d / 'field.npz', **out)
        meta = dict(phase=PHASE, tag=tag, model=SNAP['model'], n_species=n, finished=now(),
                    cases=[{k: c[k] for k in ('subject', 'code', 'genus', 'family', 'gold',
                                              'form', 'form_name', 'name0', 'name1', 'last',
                                              'name_text')} for c in cases],
                    capture=list(CAPTURE.values()), pre=PRE_TEXT, post=POST_TEXT)
        hashes = {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in out.items()}
        meta['file_hashes'] = hashes
        (d / 'run.json').write_text(json.dumps(meta, indent=1), encoding='utf8')
        log('saved', nb, nb)
    return d / 'field.npz'


# ---------- analysis (CPU) ----------

def ridge_fit(X, Y, groups, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Ridge with genus 5-fold CV alpha selection. X standardized by train stats.
    Returns (predict_fn(mu, sd, W, b), alpha)."""
    rng = np.random.default_rng(SEED)
    gens = np.unique(groups)
    perm = rng.permutation(gens)
    folds = np.array_split(perm, 5)
    best, best_a = None, None
    for a in alphas:
        errs = []
        for fo in folds:
            te = np.isin(groups, fo)
            tr = ~te
            if tr.sum() < 10 or te.sum() < 5:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            Z, Zt = (X[tr] - mu) / sd, (X[te] - mu) / sd
            d = Z.shape[1]
            A = Z.T @ Z + a * np.eye(d)
            Wp = np.linalg.solve(A, Z.T @ (Y[tr] - Y[tr].mean(0)))
            pred = Zt @ Wp + Y[tr].mean(0)
            errs.append(float(((pred - Y[te]) ** 2).mean()))
        if errs and (best is None or np.mean(errs) < best):
            best, best_a = np.mean(errs), a
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    d = Z.shape[1]
    Wp = np.linalg.solve(Z.T @ Z + best_a * np.eye(d), Z.T @ (Y - Y.mean(0)))
    def predict(Xt):
        return (Xt - mu) / sd @ Wp + Y.mean(0)
    return predict, best_a


def trigram_vec(text):
    v = np.zeros(TRI_BUCKETS, dtype=np.float64)
    for g in tri(text):
        v[hash(g) % TRI_BUCKETS] = 1.0
    return v


def lens_readout(H, E_by_color):
    """H (...,5120) -> (...,11) logsumexp over each color's choice tokens."""
    shape = H.shape[:-1]
    H2 = H.reshape(-1, H.shape[-1])
    out = np.zeros((H2.shape[0], 11))
    for ci, ids in enumerate(CHOICES):
        z = H2 @ E_by_color[ci].T
        mx = z.max(1, keepdims=True)
        out[:, ci] = mx[:, 0] + np.log(np.exp(z - mx).sum(1))
    return out.reshape(*shape, 11)


def mode_plan():
    d = OUT / 'plan'
    d.mkdir(parents=True, exist_ok=True)
    cases, stat = select_cases()
    subs, rows = bank_rows()
    # genus coverage assertion: every test genus has >=2 bank species
    bank_gen = {}
    for v in subs:
        bank_gen.setdefault(v['genus'], 0)
        bank_gen[v['genus']] += 1
    for c in cases:
        assert bank_gen.get(c['genus'], 0) >= 2, 'genus coverage'
    # rotation subset: genera with >=2 test species
    tg = {}
    for c in cases:
        tg.setdefault(c['genus'], set()).add(c['subject'])
    rot_genera = sum(1 for v in tg.values() if len(v) >= 2)
    rot_species = sum(len(v) for v in tg.values() if len(v) >= 2)
    P0 = dict(n_species=len(set(c['subject'] for c in cases)), n_rows=len(cases),
              rot_genera=rot_genera, rot_species=rot_species)
    doc = dict(phase=PHASE, created=now(), model=SNAP['model'], pool=stat,
               pre=PRE_TEXT, post=POST_TEXT, prereg='plan/PREREG.md',
               P0=P0, seed=SEED, capture=list(CAPTURE.values()),
               gates=['P0 test>=120 species & >=20 genera else descriptive',
                      'G1 behavior MSE: A vs genus-prior, genus bootstrap lower>0 & rotation p<0.05',
                      'G2 A vs trigram and A vs last-token same criterion',
                      'G3 name_hs8 logit-lens same as G1',
                      'forbidden: selecting on test responses; forecast success != autonomous use'])
    (d / 'offline_plan.json').write_text(json.dumps(doc, indent=1), encoding='utf8')
    np.save(d / 'cases_meta.npy', np.array([json.dumps(c) for c in cases], dtype=object), allow_pickle=True)
    print(now(), 'plan frozen', sha(d / 'offline_plan.json'), json.dumps(P0), json.dumps(stat))
    assert P0['n_species'] >= 120 and len(set(c['genus'] for c in cases)) >= 20, 'P0 precheck'


def mode_smoke():
    cases, _ = select_cases()
    tok = tokenizer()
    for c in cases[:16]:
        assert tok.decode(c['ids'][c['name0']:c['name1'] + 1]) == c['name_text'], 'span decode'
        assert tok.decode(c['ids']).startswith('Regional flora record.'), 'template'
    small = cases[:16]
    path = run_forward('smoke', small)
    F = np.load(path)
    sc = F['score']
    assert np.isfinite(sc).all() and np.isfinite(F['name_hs8']).all(), 'finite'
    pred = sc.argmax(2)
    gold = np.array([c['gold'] for c in small]).reshape(-1, 2)
    agree = (pred == gold[:, None]).mean()
    print(now(), 'SMOKE n=8 species, top1==gold rate', round(float(agree), 3),
          'score range', round(float(sc.min()), 2), round(float(sc.max()), 2),
          'hs8 norm median', round(float(np.linalg.norm(F['name_hs8'], axis=-1).mean()), 1))


def mode_main():
    cases, _ = select_cases()
    run_forward('main', cases)


def mode_analyze():
    d = OUT / 'analysis'
    d.mkdir(parents=True, exist_ok=True)
    log = Logger(d)
    subs, rows = bank_rows()
    cases_meta = [json.loads(x) for x in np.load(OUT / 'plan/cases_meta.npy', allow_pickle=True)]
    Fb = np.load(BANK_FIELD)
    Ft = np.load(OUT / 'main/field.npz')
    n_test = len(cases_meta) // 2
    log('load bank features', 0, 1)

    # ---- bank features: name-span embedding sum per (subject, form) ----
    tok = tokenizer()
    all_tok = set()
    for r in rows:
        all_tok.update(r['ids'][r['pos'][4]:r['pos'][5] + 1])
    for c in cases_meta:
        all_tok.update(c['ids'][c['name0']:c['name1'] + 1])
    for grp in CHOICES:
        all_tok.update(grp)
    want, E = embed_table(all_tok)
    Epos = {t: i for i, t in enumerate(want)}
    log('embed rows', 0, 1, f'n_unique={len(want)}')

    Xb = np.zeros((334, 2, 5120))
    lastb = np.zeros((334, 2, 5120))
    triB = np.zeros((334, 2, TRI_BUCKETS))
    for s in range(334):
        for f in range(2):
            r = rows[4 * s + 2 * f]
            sp = r['ids'][r['pos'][4]:r['pos'][5] + 1]
            Xb[s, f] = E[[Epos[t] for t in sp]].sum(0)
            lastb[s, f] = E[Epos[sp[-1]]]
            triB[s, f] = trigram_vec(tok.decode(sp))
    Y1b = Fb['score'][:, 0, :].reshape(334, 2, 2, 11).mean(2)  # variant A, mean over frames
    # row order check: j = 4s + 2f + fr  -> reshape(334,2,2,...) indexes [s,f,fr]
    chk = Fb['score'][:, 0, :].reshape(334, 2, 2, 11)
    assert np.allclose(chk[:, 0, 0], Fb['score'][np.arange(0, 1336, 4), 0, :11]), 'row order s,f,fr'
    # Y2: name_hs8 logit-lens
    E_by_color = [E[[Epos[t] for t in grp]] for grp in CHOICES]
    Y2b = lens_readout(Fb['name_hs8_A'], E_by_color).reshape(334, 2, 2, 11).mean(2)
    log('bank features', 1, 1)

    # ---- test features ----
    Xt = np.zeros((n_test, 2, 5120))
    lastt = np.zeros((n_test, 2, 5120))
    triT = np.zeros((n_test, 2, TRI_BUCKETS))
    gold_t = np.zeros((n_test, 2), dtype=int)
    subj_t = np.zeros(n_test, dtype=int)
    for j, c in enumerate(cases_meta):
        s, f = j // 2, j % 2
        sp = c['ids'][c['name0']:c['name1'] + 1]
        Xt[s, f] = E[[Epos[t] for t in sp]].sum(0)
        lastt[s, f] = E[Epos[sp[-1]]]
        triT[s, f] = trigram_vec(c['name_text'])
        gold_t[s, f] = c['gold']
        subj_t[s] = c['subject']
    Y1t = Ft['score']  # (n,2,11)
    Y2t = lens_readout(Ft['name_hs8'], E_by_color)  # (n,2,11)
    genus_b = np.array([v['genus'] for v in subs])
    genus_t = np.array([c['genus'] for c in cases_meta][::2])
    gold_flat = np.concatenate([gold_t[:, 0], gold_t[:, 1]])

    def flat(A):
        return A.reshape(-1, A.shape[-1]) if A.ndim > 2 else A

    results = {}
    for tagY, Yb, Yt in [('Y1_behavior', Y1b, Y1t), ('Y2_lens', Y2b, Y2t)]:
        # flatten species x form
        Xtr = np.concatenate([Xb[:, 0], Xb[:, 1]], 0)
        XtrL = np.concatenate([lastb[:, 0], lastb[:, 1]], 0)
        XtrTri = np.concatenate([triB[:, 0], triB[:, 1]], 0)
        gtr = np.concatenate([genus_b, genus_b], 0)
        Ytr = np.concatenate([Yb[:, 0], Yb[:, 1]], 0)
        Xte = np.concatenate([Xt[:, 0], Xt[:, 1]], 0)
        XteL = np.concatenate([lastt[:, 0], lastt[:, 1]], 0)
        XteTri = np.concatenate([triT[:, 0], triT[:, 1]], 0)
        gte = np.concatenate([genus_t, genus_t], 0)
        Yte = np.concatenate([Yt[:, 0], Yt[:, 1]], 0)
        # genus-prior baseline: bank genus mean
        gen_mean = {}
        for g in np.unique(gtr):
            gen_mean[g] = Ytr[gtr == g].mean(0)
        B2 = np.stack([gen_mean[g] for g in gte])
        # ridge predictors
        res = {}
        for nm, Xa, Xb_ in [('A', Xtr, Xte), ('B1', XtrTri, XteTri), ('B3', XtrL, XteL)]:
            pred_fn, alpha = ridge_fit(Xa, Ytr, gtr)
            res[nm] = (pred_fn(Xb_), alpha)
        preds = {nm: res[nm][0] for nm in ['A', 'B1', 'B3']}
        preds['B2'] = B2
        mses = {nm: ((preds[nm] - Yte) ** 2).mean(1) for nm in preds}
        # top1 agreement & gold hit
        top1 = {nm: float((preds[nm].argmax(1) == Yte.argmax(1)).mean()) for nm in preds}
        goldhit = {nm: float((preds[nm].argmax(1) == gold_flat).mean()) for nm in preds}
        # genus-clustered bootstrap on paired MSE deltas
        rng = np.random.default_rng(SEED)
        ug = np.unique(gte)
        gidx = {g: np.flatnonzero(gte == g) for g in ug}

        def boot(lo_a, hi_b):
            """A advantage = MSE(lo_a baseline) - MSE(hi_b=A); positive means A better."""
            deltas = mses[lo_a] - mses[hi_b]
            draws = []
            for _ in range(4000):
                pick = rng.choice(len(ug), len(ug), replace=True)
                ix = np.concatenate([gidx[ug[p]] for p in pick])
                draws.append(deltas[ix].mean())
            return float(deltas.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))
        boots = {f'A-vs-{lo}': boot(lo, 'A') for lo in ['B2', 'B1', 'B3']}
        # within-genus rotation permutation (genera with >=2 test species), species-level:
        # flattened arrays are form-major (rows 0..n-1 taxon, n..2n-1 alias); a species
        # contributes rows {s, n+s}; rotation moves both forms of the species together
        perm_g = [g for g in ug if int((genus_t == g).sum()) >= 2]
        sp_order = {g: np.flatnonzero(genus_t == g) for g in perm_g}
        perm_rows = np.concatenate([np.concatenate([g, g + n_test]) for g in sp_order.values()])
        obs = float((mses['B2'] - mses['A'])[perm_rows].mean())
        R = 1000
        prng = np.random.default_rng(SEED)
        predA = res['A'][0]
        null = []
        for _ in range(R):
            Yperm = Yte.copy()
            for g in perm_g:
                ix = sp_order[g]
                k = int(prng.integers(1, len(ix)))
                src = np.roll(ix, k)  # donor species of the target
                Yperm[ix] = Yte[src]
                Yperm[ix + n_test] = Yte[src + n_test]
            mB2 = ((B2 - Yperm) ** 2).mean(1)
            mA = ((predA - Yperm) ** 2).mean(1)
            null.append(float((mB2[perm_rows] - mA[perm_rows]).mean()))
        pval = float((np.array(null) >= obs).mean())
        nq = np.quantile(null, [.025, .25, .5, .75, .975]).tolist()
        print(now(), tagY, 'perm obs', round(obs, 4), 'p', round(pval, 4),
              'null q', [round(x, 4) for x in nq], 'perm_rows', len(perm_rows))
        results[tagY] = dict(mses_mean={k: float(v.mean()) for k, v in mses.items()},
                             boots=boots, top1=top1, goldhit=goldhit,
                             alphas={k: v[1] for k, v in res.items()},
                             perm=dict(obs=obs, p=pval, R=R, n_perm_genera=len(perm_g),
                                       null_q=[round(float(x), 4) for x in nq]))
        log(tagY, 1, 1, json.dumps({k: results[tagY][k] for k in ('mses_mean', 'top1')}))

    with (d / 'stats.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['target', 'item', 'value'])
        for tagY, r in results.items():
            for k, v in r['mses_mean'].items():
                w.writerow([tagY, 'mse_' + k, round(v, 6)])
            for k, v in r['boots'].items():
                w.writerow([tagY, f'boot_{k}_mean', round(v[0], 6)])
                w.writerow([tagY, f'boot_{k}_lo', round(v[1], 6)])
                w.writerow([tagY, f'boot_{k}_hi', round(v[2], 6)])
            for k, v in r['top1'].items():
                w.writerow([tagY, 'top1_' + k, round(v, 6)])
            for k, v in r['goldhit'].items():
                w.writerow([tagY, 'goldhit_' + k, round(v, 6)])
            w.writerow([tagY, 'alpha_A', r['alphas']['A']])
            w.writerow([tagY, 'perm_obs', round(r['perm']['obs'], 6)])
            w.writerow([tagY, 'perm_p', round(r['perm']['p'], 6)])
            w.writerow([tagY, 'perm_R', r['perm']['R']])
    # gates
    def gate(r, base):
        b = r['boots'][f'A-vs-{base}']
        return dict(boot_lower_gt0=bool(b[1] > 0), p_lt05=bool(r['perm']['p'] < 0.05),
                    mean_delta=round(b[0], 6), lo=round(b[1], 6), hi=round(b[2], 6),
                    p=round(r['perm']['p'], 4))
    gates = dict(G1=gate(results['Y1_behavior'], 'B2'),
                 G2a=gate(results['Y1_behavior'], 'B1'),
                 G2b=gate(results['Y1_behavior'], 'B3'),
                 G3=gate(results['Y2_lens'], 'B2'))
    doc = dict(phase=PHASE, finished=now(), n_test_species=int(n_test),
               results={k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
               gates=gates,
               verdict='PASS' if all(gates[k]['boot_lower_gt0'] and gates[k]['p_lt05']
                                     for k in ('G1', 'G2a', 'G2b')) else 'FAIL_or_partial')
    (d / 'summary.json').write_text(json.dumps(doc, indent=1), encoding='utf8')
    print(now(), 'gates', json.dumps(gates, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    dict(plan=mode_plan, smoke=mode_smoke, main=mode_main, analyze=mode_analyze)[mode]()
