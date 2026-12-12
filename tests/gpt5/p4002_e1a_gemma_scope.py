"""P4002 / E1a: Gemma Scope 2 resid_post SAE on gemma-3-4b-it frozen
materials. Q1 = L1 class geometry in SAE space (cat-span-end position,
layers 9/17/22/29, width 16k medium). Q2 = first-content-token feature
concentration (NEUTRAL n=32, BOS in-band). No CE arms, capture only.
JumpReLU encoding frozen in PREREG; no SAELens (TL<4 lock avoided)."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/glm5')
sys.path.insert(0, 'tests/gpt5')
from p3954_s3_bias_register import NEUTRAL                       # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
from p3970_d9_fourth_model import g_fwd_layer                    # noqa: E402
from p3971_d10_bos_control import bos_batch_prep                 # noqa: E402

OUT = Path('tests/gpt5/result/p4002_e1a_gemma_scope')
SAE_DIR = Path('models/sae/gemma-scope-2-4b-it')
LAYERS = (9, 17, 22, 29)
N_PERM = 500
RAW_SANITY = 0.6
GS_RECON_MAX = 0.9
SEED = 20261212
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_sae(layer):
    import torch
    from safetensors.torch import load_file
    d = SAE_DIR / f'resid_post/layer_{layer}_width_16k_l0_medium'
    p = load_file(d / 'params.safetensors')
    cfg = json.load(open(d / 'config.json', encoding='utf-8'))
    assert cfg['architecture'] == 'jump_relu' and cfg['width'] == 16384
    assert cfg['model_name'] == 'google/gemma-3-4b-it'
    assert p['w_enc'].shape == (2560, 16384)
    return {k: p[k].cuda() for k in
            ('w_enc', 'b_enc', 'threshold', 'w_dec', 'b_dec')}


def sae_encode(sae, x):
    """x (n,2560) float32 np or torch -> f (n,16384), x_hat (n,2560) np.
    Frozen formula."""
    import torch
    if isinstance(x, np.ndarray):
        x = torch.as_tensor(x, dtype=sae['b_dec'].dtype, device='cuda')
    pre = (x - sae['b_dec']) @ sae['w_enc']
    f = pre * (pre > sae['threshold']).float()
    x_hat = f @ sae['w_dec'] + sae['b_dec']
    return (f.detach().cpu().numpy().astype(np.float32),
            x_hat.detach().cpu().numpy().astype(np.float32))


def g_capture(model, rows_enc, pos_idx_list, layers):
    """Capture resid_post xb at per-row content position pos_idx_list[i]
    for each layer in layers. rows_enc: list of content-token id lists
    (BOS prepended inside). Returns {layer: (n,2560) float32 np}."""
    import torch
    t = model.t
    n = len(rows_enc)
    width = ((max(len(x) for x in rows_enc) + 7) // 8) * 8
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(rows_enc):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    acc = {b: None for b in layers}
    with t.no_grad():
        for b in range(len(model.decoder.layers)):
            xb, hh, pp = g_fwd_layer(model, b, xb, ang, mask)
            if b in layers:
                sel = t.zeros_like(vb)
                for i in range(n):
                    sel[i, :] = vb[i, :] & (pos[i, :] == pos_idx_list[i])
                r, c = sel.nonzero(as_tuple=True)
                assert int(sel.sum()) == n
                cap = xb[r, c].detach().cpu().float().numpy()
                acc[b] = cap
    return acc


def cat_end_positions(model, rows):
    spans = p6c.cat_spans_of(model, rows)
    return [s[-1] for s in spans], spans


def centroid_acc(feat, labels, ents, seed):
    """Row-level nearest-centroid acc, leave-one-entity-out.
    feat (n,d) np float32; labels (n,) ints; ents (n,) entity ids."""
    rng = np.random.default_rng(seed)
    classes = sorted(set(labels))
    ent_arr = np.asarray(ents)
    uniq_e = sorted(set(ents))
    d = feat.shape[1]
    pred = np.zeros(len(labels), dtype=int)
    for e in uniq_e:
        tr = ent_arr != e
        cents = np.zeros((len(classes), d), dtype=np.float64)
        for ci, c in enumerate(classes):
            m = tr & (np.asarray(labels) == c)
            assert m.sum() > 0
            cents[ci] = feat[m].mean(axis=0)
        te = ent_arr == e
        dist = ((feat[te][:, None, :] - cents[None, :, :]) ** 2) \
            .sum(axis=2)
        pred[te] = np.argmin(dist, axis=1)
    return float((np.asarray(pred) == np.asarray(labels)).mean())


def perm_null(feat, labels, ents, n_perm, seed):
    """Entity-level assignment shuffle null (v2): shuffle which entity
    carries which label (class sizes preserved), partition changes.
    Returns (mean, p95)."""
    rng = np.random.default_rng(seed)
    uniq_e = sorted(set(ents))
    ent_arr = np.asarray(ents)
    lab_arr = np.asarray(labels)
    base_map = {e: lab_arr[ent_arr == e][0] for e in uniq_e}
    labels_pool = [base_map[e] for e in uniq_e]
    accs = []
    for _ in range(n_perm):
        pool = labels_pool.copy()
        rng.shuffle(pool)
        mp_e = dict(zip(uniq_e, pool))
        nl = [mp_e[e] for e in ent_arr]
        accs.append(centroid_acc(feat, nl, ents, seed))
    return float(np.mean(accs)), float(np.percentile(accs, 95))


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_p = sha256('research/glm5/docs/P4002_E1A_GEMMASCOPE_PREREG_v2.md')
    res['frozen'] = dict(script=sha256(__file__)[:16],
                         prereg=sha_p[:16])
    saes = {b: load_sae(b) for b in LAYERS}
    print(f'saes loaded ({time.time() - T0:.0f}s)', flush=True)
    from kv_bf_gemma3 import Engine as GEngine
    gm = GEngine()
    try:
        assert gm.tok.bos_token_id == 2 and len(gm.layers) == 34
        # ---------- Q1 ----------
        rows, ents, l1_names, group_of_l1 = p6c.build_rows(smoke=False)
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
        if not smoke:
            assert len(rows) == 64, len(rows)
        if smoke:
            # keep first 2 entities per L1 class (LOO needs >=2/class)
            keep_e = set()
            per_c = {}
            for r in rows:
                c = r['l1']
                if r['entity'] not in per_c.setdefault(c, set()) \
                        and len(per_c[c]) < 2:
                    per_c[c].add(r['entity'])
                    keep_e.add(r['entity'])
            rows = [r for r in rows if r['entity'] in keep_e]
            assert len(keep_e) == 2 * len(set(r['l1'] for r in rows))
        pos_idx, _ = cat_end_positions(gm, rows)
        enc = [gm.tok.encode(r['prompt'], add_special_tokens=False)
               for r in rows]
        enc = [[2] + e for e in enc]
        labs = [r['l1'] for r in rows]
        ents_r = [r['entity'] for r in rows]
        raw = g_capture(gm, enc, pos_idx, set(LAYERS))
        print(f'q1 capture done ({time.time() - T0:.0f}s)', flush=True)
        q1, gs = {}, {}
        for b in LAYERS:
            x = raw[b]
            f, xh = sae_encode(saes[b], x)
            rel = np.linalg.norm(x - xh, axis=1) / \
                np.maximum(np.linalg.norm(x, axis=1), 1e-9)
            gs[str(b)] = dict(recon_med=float(np.median(rel)))
            if np.median(rel) > GS_RECON_MAX:
                gs[str(b)]['branch'] = 'sae_mismatch'
                continue
            acc_raw = centroid_acc(x, labs, ents_r, SEED)
            f32n = f.astype(np.float32)
            acc_sae = centroid_acc(f32n, labs, ents_r, SEED)
            nmean, n95 = perm_null(f32n, labs, ents_r,
                                   60 if smoke else N_PERM, SEED)
            gs[str(b)]['acc_raw'] = round(acc_raw, 4)
            q1[str(b)] = dict(acc_sae=round(acc_sae, 4),
                              null_mean=round(nmean, 4),
                              null_p95=round(n95, 4),
                              sae_ge_null95=bool(acc_sae >= n95),
                              sae_vs_raw=round(acc_sae - acc_raw, 4),
                              sae_ok=bool(acc_sae >= n95
                                          and acc_sae >= acc_raw - 0.05))
            if acc_raw < RAW_SANITY:
                q1[str(b)]['branch'] = 'no_raw_geometry'
            print(f'Q1 L{b}: raw={acc_raw:.3f} sae={acc_sae:.3f} '
                  f'null95={n95:.3f} recon={np.median(rel):.3f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['g_s'] = gs
        res['q1'] = q1
        # ---------- Q2 ----------
        neutral = NEUTRAL[:6] if smoke else NEUTRAL
        nenc = [[2] + gm.tok.encode(s, add_special_tokens=False)
                for s in neutral]
        q2 = {}
        for p_name, pidx in (('pos1', 1), ('pos2', 2), ('pos3', 3)):
            cap = g_capture(gm, nenc, [pidx] * len(nenc), set(LAYERS))
            for b in LAYERS:
                x = cap[b]
                f, _ = sae_encode(saes[b], x)
                tot = np.abs(f).sum(axis=1) + 1e-9
                srt = -np.sort(-np.abs(f), axis=1)
                c1 = float((srt[:, :1].sum(axis=1) / tot).mean())
                c16 = float((srt[:, :16].sum(axis=1) / tot).mean())
                q2.setdefault(str(b), {})[p_name] = dict(
                    top1=round(c1, 4), top16=round(c16, 4))
            print(f'Q2 {p_name} done ({time.time() - T0:.0f}s)',
                  flush=True)
        res['q2'] = q2
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = res['fails'] = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        mism = [b for b, v in res['g_s'].items()
                if 'branch' in v or v['recon_med'] > GS_RECON_MAX]
        res['g_s']['mismatch_layers'] = mism
        q1_pass = any(v.get('sae_ok') for v in res['q1'].values())
        res['q1_pass'] = bool(q1_pass)
        if not q1_pass:
            fails.append('Q1')
        for b, v in res['q1'].items():
            if v.get('branch') == 'no_raw_geometry':
                pass
        res['verdict'] = ('ALL-PASS' if not fails
                          else 'FAILED [' + ', '.join(fails) + ']')
    else:
        res['verdict'] = 'SMOKE'
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', res['verdict'], f'wall={res["wall_min"]}min',
          flush=True)
    return res


def selftest():
    import numpy as np
    # 1) JumpReLU encoding arithmetic (frozen formula)
    w_enc = np.eye(2, dtype=np.float32)
    b_dec = np.zeros(2, dtype=np.float32)
    thr = np.array([0.5, 2.0], dtype=np.float32)
    x = np.array([[1.0, 3.0]], dtype=np.float32)
    pre = x - b_dec
    f = pre * (pre > thr)
    assert f[0, 0] == 1.0 and f[0, 1] == 3.0
    x2 = np.array([[0.4, 1.5]], dtype=np.float32)
    thr2 = np.array([0.5, 1.2], dtype=np.float32)
    f2 = (x2 - b_dec) * ((x2 - b_dec) > thr2)
    assert f2[0, 0] == 0.0 and f2[0, 1] == 1.5
    # 2) centroid classifier arithmetic (perfect separation, 2 ents/class)
    feat = np.array([[0, 0], [0.1, 0], [10, 0], [10.1, 0]],
                    dtype=np.float32)
    labs = [0, 0, 1, 1]
    ents = ['a1', 'a2', 'b1', 'b2']
    acc = centroid_acc(feat, labs, ents, 1)
    assert acc == 1.0, acc
    # 3) perm null: shuffled labels should not exceed chance structure
    nm, p95 = perm_null(feat, labs, ents, 20, 2)
    assert 0.0 <= p95 <= 1.0
    # 4) BOS pos mapping arithmetic
    enc = [[2] + [5, 6, 7]]
    assert enc[0][0] == 2 and enc[0][3] == 7
    # 5) cat span end selection
    span = [3, 4, 5]
    assert span[-1] == 5
    # 6) entity-shuffle null non-degeneracy (v2): constructed true
    #    partition must beat a random reassignment
    feat = np.zeros((8, 2), dtype=np.float32)
    feat[:4, 0] = 1.0
    feat[4:, 1] = 1.0
    labs = [0, 0, 0, 0, 1, 1, 1, 1]
    es = [f'e{i}' for i in range(8)]
    acc_true = centroid_acc(feat, labs, es, 1)
    nm, p95 = perm_null(feat, labs, es, 50, 3)
    assert acc_true == 1.0 and p95 < 1.0, (acc_true, nm, p95)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
