"""P4154 - band-localization attribution: 2x2 grid {glm,qwen}x{last,all}.

Question: is the glm early-band / qwen late-band localization difference
(P4151 vs P4143) caused by the injection column mode (single-column 'last'
vs multi-column suffix block 'all') or by the models themselves? Arms:
full/early/late x {all,last} per frame. See PREREG_v1.md. GPU serial:
--stage main --model glm first, then --model qwen, then --stage judge.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130     # noqa: E402
import p4132_syn_ladder as M132     # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402
import p4141_head_stage_c as M141   # noqa: E402
import p4129_dirfamily2 as M29      # noqa: E402

SEED = 20261217
LATE = 20
LATE_SET = set(range(LATE + 1, M130.LAYERS))
EARLY_SET = set(range(1, LATE + 1))
assert EARLY_SET | LATE_SET == set(range(1, M130.LAYERS))
assert not (EARLY_SET & LATE_SET)
N_RECIP_QWEN = 40
GLM_SUF = ', and later she said that she'
RES = os.path.join(HERE, 'result', 'p4154_band_grid')

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines(tag):
    with open(os.path.join(RES, f'{tag}_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def build_glm_multicol():
    """glm TENSE frame with the qwen-style multi-token cloze tail."""
    places = ['the shed', 'the yard', 'the barn', 'the field']
    texts, ys = [], []
    for i, (a, b) in enumerate(zip(M141.ANIMALS, M141.FOODS)):
        plc = places[i % 4]
        texts.append(f'The{a} rested in {plc}' + GLM_SUF)
        ys.append(1)
        texts.append(f'The{b} will rest in {plc}' + GLM_SUF)
        ys.append(-1)
    return {'texts': texts, 'y': ys, 'suf': GLM_SUF}


def run_selftest():
    # band sets already asserted at import
    # restore convention synthetic
    g = np.array([1.0, 2.0]); base, nat = 0.5, 1.5
    assert np.allclose((g - base) / nat, [(1.0 - 0.5) / 1.5,
                                          (2.0 - 0.5) / 1.5])
    # qwen-style 'last' arm on glm single-column: finiteness + effect
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    seg_len = len(tok.encode(GLM_SUF, add_special_tokens=False))
    assert seg_len >= 2, f'glm suffix must be multi-token: {seg_len}'
    M130.SUF_LEN = seg_len
    fr = build_glm_multicol()
    for t in fr['texts'][:4]:
        enc = tok.encode(t, add_special_tokens=False)
        assert tok.decode(enc[-seg_len:]) == GLM_SUF, \
            f'tail misaligned: {t!r}'
    lg0, st = M130._fwd_capture(model, fr['texts'][:6])
    assert st.shape[2] == seg_len
    aid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    rec_st = st[1:4].copy()
    dst = st[0:3].copy()
    lg_all = M130._fwd_swap(model, fr['texts'][1:4], dst,
                            set(range(1, M130.LAYERS)), 'all')
    lg_last = M130._fwd_swap(model, fr['texts'][1:4], dst,
                             set(range(1, M130.LAYERS)), 'last')
    assert np.isfinite(lg_all).all() and np.isfinite(lg_last).all()
    g0 = lg0[1:4][:, aid].mean(1) - lg0[1:4][:, bid].mean(1)
    ga = lg_all[:, aid].mean(1) - lg_all[:, bid].mean(1)
    gl = lg_last[:, aid].mean(1) - lg_last[:, bid].mean(1)
    assert not np.allclose(g0, ga), 'all-mode swap no effect'
    assert not np.allclose(ga, gl), 'last vs all identical on multicol'
    log(f'selftest glm PASS (seg_len={seg_len}, all vs last differ)')
    M130.SUF_LEN = 1
    # qwen engine smoke: single swap finiteness
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    pool = json.load(open(M142.MAT, encoding='utf-8'))['pool']
    fams = M142.build_family_materials(pool, qm.tok)
    fam = fams['POL']
    sl = fam['suf_len']
    lgq, stq = M132._fwd_capture(qm, fam['lock'][:4], sl)
    lgq2 = M132._fwd_swap(qm, fam['lock'][1:4], stq[0:3],
                          set(range(1, M132.LAYERS)), sl, 'last')
    assert np.isfinite(lgq2).all()
    log(f'selftest qwen PASS (suf_len={sl}, last-mode finite)')
    return True


def glm_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4154, 'model': 'glm', 'seed': SEED,
              'late_band_from': LATE, 'frames': {}, 'precheck': {}}

    # --- single-column frame (P4151 replication) ---
    single = M141.build_frames()['T_ref']
    lg, _ = M130._fwd_capture(model, single['texts'])
    aid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.PAST_W])
    bid = np.array([tok.encode(w, add_special_tokens=False)[0]
                    for w in M29.FUT_W])
    g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
    y = np.array(single['y'])
    nat_s = float(g[y == 1].mean() - g[y == -1].mean())
    report['precheck']['single'] = {'nat_logit': nat_s}
    log(f'precheck single-col: nat={nat_s:+.3f}')

    # --- multi-column frame ---
    M130.SUF_LEN = len(tok.encode(GLM_SUF, add_special_tokens=False))
    multi = build_glm_multicol()
    lgm, _ = M130._fwd_capture(model, multi['texts'])
    gm = lgm[:, aid].mean(1) - lgm[:, bid].mean(1)
    ym = np.array(multi['y'])
    nat_m = float(gm[ym == 1].mean() - gm[ym == -1].mean())
    report['precheck']['multi'] = {'nat_logit': nat_m,
                                   'suf_len': M130.SUF_LEN}
    log(f'precheck multi-col: nat={nat_m:+.3f} '
        f'suf_len={M130.SUF_LEN}')

    all_layers = set(range(1, M130.LAYERS))
    for name, fr, natt in (('single', single, nat_s),
                           ('multi', multi, nat_m)):
        texts = fr['texts']
        n2 = len(texts) // 2
        don_rows = list(range(0, len(texts), 2))
        rec_rows = list(range(1, len(texts), 2))
        lg_base, st = M130._fwd_capture(model, texts)
        gg = lg_base[:, aid].mean(1) - lg_base[:, bid].mean(1)
        g_rec_base = float(gg[rec_rows].mean())
        don_st = st[don_rows]
        rec_st = st[rec_rows]
        rec_texts = [texts[r] for r in rec_rows]

        def restore(lg_after):
            g2 = lg_after[:, aid].mean(1) - lg_after[:, bid].mean(1)
            return float((g2.mean() - g_rec_base) / natt)

        arms = {}
        for mode in ('last', 'all'):
            if name == 'single' and mode == 'all':
                continue     # identical to 'last' at SUF_LEN=1
            for band, layers in (('full', all_layers),
                                 ('early', EARLY_SET),
                                 ('late', LATE_SET)):
                lg_after = M130._fwd_swap(model, rec_texts, don_st,
                                          layers, mode)
                arms[f'{band}_{mode}'] = restore(lg_after)
                log(f'{name} {band}_{mode}: {arms[f"{band}_{mode}"]:+.3f}')
        report['frames'][name] = {'nat_logit': natt,
                                  'g_rec_base': g_rec_base,
                                  'n_recip': n2, 'arms': arms,
                                  'per_sentence_full': None}
        lg_full = M130._fwd_swap(model, rec_texts, don_st, all_layers,
                                 'last')
        g2 = lg_full[:, aid].mean(1) - lg_full[:, bid].mean(1)
        report['frames'][name]['per_sentence_full'] = (
            ((g2 - g_rec_base) / natt).tolist())

    M130.SUF_LEN = 1
    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_glm.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('glm')
    log(f'glm main done ({report["elapsed_s"]}s)')
    return True


def qwen_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    model = Engine()
    rng = np.random.RandomState(SEED)
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    pool = mat['pool']
    fams = M142.build_family_materials(pool, model.tok)
    report = {'phase': 4154, 'model': 'qwen', 'seed': SEED,
              'late_band_from': LATE, 'n_recip': N_RECIP_QWEN,
              'materials_sha': mat['pool_sha256'], 'frames': {},
              'precheck': {}}
    all_layers = set(range(1, M132.LAYERS))

    for f in ('POL', 'TENSE', 'NUM'):
        fam = fams[f]
        sl = fam['suf_len']
        texts = fam['lock']
        n2 = len(texts) // 2
        pick = sorted(rng.choice(n2, min(N_RECIP_QWEN, n2),
                                 replace=False).tolist())
        rec_rows = [2 * i + 1 for i in pick]
        don_rows = [2 * i for i in pick]
        base_lg, st = M142.capture_family(model, fam, texts, f + '/lock')
        gaps = M142.gaps_of(fam, base_lg)
        g_rec_base = float(gaps[rec_rows].mean())
        nat = float(gaps[don_rows].mean() - gaps[rec_rows].mean())
        report['precheck'][f] = {'nat_logit': nat, 'n_pool': n2,
                                 'picked': pick}
        ok = nat >= 0.3
        report['precheck'][f]['pass'] = bool(ok)
        log(f'precheck {f}: nat={nat:+.3f} n_pool={n2} pass={ok}')
        if not ok:
            report['frames'][f] = {'aborted': True}
            continue
        don_st = st[don_rows]
        rec_texts = [texts[r] for r in rec_rows]

        def restore(lg_after):
            g2 = M142.gaps_of(fam, lg_after)
            return float((g2.mean() - g_rec_base) / nat)

        arms = {}
        for mode in ('all', 'last'):
            for band, layers in (('full', all_layers),
                                 ('early', EARLY_SET),
                                 ('late', LATE_SET)):
                lg_after = M132._fwd_swap(model, rec_texts, don_st,
                                          layers, sl, mode)
                arms[f'{band}_{mode}'] = restore(lg_after)
                log(f'{f} {band}_{mode}: {arms[f"{band}_{mode}"]:+.3f}')
        report['frames'][f] = {'nat_logit': nat,
                               'g_rec_base': g_rec_base,
                               'arms': arms}
        lg_full = M132._fwd_swap(model, rec_texts, don_st, all_layers,
                                 sl, 'all')
        g2 = M142.gaps_of(fam, lg_full)
        report['frames'][f]['per_sentence_full'] = (
            ((g2 - g_rec_base) / nat).tolist())

    report['elapsed_s'] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_qwen.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    save_lines('qwen')
    log(f'qwen main done ({report["elapsed_s"]}s)')
    return True


def judge():
    rg = json.load(open(os.path.join(RES, 'report_glm.json'),
                        encoding='utf-8'))
    rq = json.load(open(os.path.join(RES, 'report_qwen.json'),
                        encoding='utf-8'))
    out = {'phase': 4154, 'grid': {}, 'gates': {}}

    def add_grid(model, fname, fr):
        if 'arms' not in fr:
            out['grid'][f'{model}:{fname}'] = {'aborted': True}
            return
        a = fr['arms']
        full = a.get('full_all', a.get('full_last'))
        out['grid'][f'{model}:{fname}'] = {
            'full_all': a.get('full_all'),
            'early_all': a.get('early_all'),
            'late_all': a.get('late_all'),
            'full_last': a.get('full_last'),
            'early_last': a.get('early_last'),
            'late_last': a.get('late_last'),
            'full_ref': full,
            'early_all_ratio': (a.get('early_all') / full
                                if a.get('early_all') is not None else None),
            'late_all_ratio': (a.get('late_all') / full
                               if a.get('late_all') is not None else None),
            'early_last_ratio': (a.get('early_last') / full
                                 if a.get('early_last') is not None
                                 else None),
            'late_last_ratio': (a.get('late_last') / full
                                if a.get('late_last') is not None
                                else None)}

    for fname, fr in rg['frames'].items():
        add_grid('glm', fname, fr)
    for fname, fr in rq['frames'].items():
        add_grid('qwen', fname, fr)

    # gates
    q_ok = [f for f, fr in rq['frames'].items() if not fr.get('aborted')]
    g_ok = [f for f, fr in rg['frames'].items()]
    g_b0 = {}
    for f in q_ok:
        gr = out['grid'][f'qwen:{f}']
        g_b0[f'qwen_{f}_late_all_ge_0.8'] = bool(
            gr['late_all_ratio'] >= 0.8)
    for f in g_ok:
        if f == 'single':
            gr = out['grid']['glm:single']
            g_b0['glm_single_early_ge_0.6'] = bool(
                gr['early_last_ratio'] >= 0.6)
    out['gates']['G_B0'] = g_b0

    q_last_ok = []
    for f in q_ok:
        gr = out['grid'][f'qwen:{f}']
        cond1 = gr['late_last_ratio'] <= 0.6 * max(gr['late_all_ratio'],
                                                   1e-9)
        cond2 = gr['early_last_ratio'] >= 0.5
        q_last_ok.append(bool(cond1 and cond2))
    g_all_ok = []
    for f in g_ok:
        if f == 'multi':
            gr = out['grid']['glm:multi']
            g_all_ok.append(bool(gr['late_all_ratio'] >= 0.8))
    out['gates']['G_B1_qwen_last_migrates'] = {
        'per_frame': {f: v for f, v in zip(q_ok, q_last_ok)},
        'pass': bool(sum(q_last_ok) >= max(1, len(q_last_ok) - 1))}
    out['gates']['G_B2_glm_all_migrates'] = {
        'per_frame': {'glm:multi': g_all_ok[0] if g_all_ok else None},
        'pass': bool(g_all_ok and all(g_all_ok))}

    b1 = out['gates']['G_B1_qwen_last_migrates']['pass']
    b2 = out['gates']['G_B2_glm_all_migrates']['pass']
    if b1 and not b2:
        verdict = 'BAND_DESIGN_DRIVEN'
    elif b2 and not b1:
        verdict = 'BAND_MODEL_DRIVEN'
    elif b1 and b2:
        verdict = 'BAND_INTERACTION'
    else:
        verdict = 'BAND_UNRESOLVED'
    out['verdict'] = verdict
    with open(os.path.join(RES, 'report_verdict.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(out, fh, indent=1, default=bool)
    print(json.dumps({'grid': out['grid'], 'gates': out['gates'],
                      'verdict': verdict}, indent=1, default=bool))
    return True


if __name__ == '__main__':
    argv = sys.argv
    stage = argv[argv.index('--stage') + 1] if '--stage' in argv \
        else 'selftest'
    if stage == 'selftest':
        ok = run_selftest()
    elif stage == 'main':
        model = argv[argv.index('--model') + 1]
        ok = glm_main() if model == 'glm' else qwen_main()
    elif stage == 'judge':
        ok = judge()
    else:
        raise SystemExit(f'unknown stage {stage}')
    sys.exit(0 if ok else 1)
