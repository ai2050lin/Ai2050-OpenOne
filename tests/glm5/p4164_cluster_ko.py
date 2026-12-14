"""P4164: cluster-level KO over corrected-family candidate bands.

MOTIVATION (P4163 defect #1): single-head KO cannot rule out cluster-level
writing.  This phase KO's whole candidate bands simultaneously.
CARRY-OVER FIX: P4161 assigned ledger new_candidates (no family field) to
F_cls by default, so 9 heads were single-KO'd on the wrong family endpoint.
All 44 heads are re-tested here on their corrected family endpoint
(Stage-B argmax for ledger, P4160 families_hit[0] for z15 new).
PREREG_v1 frozen before main.
"""
import os
import sys
import json
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130
import p4141_head_stage_c as M141
import p4129_dirfamily2 as M29
import p4121_sempol as M21
import p4122_clozesteer as M22
from p4147_head_writer import fwd          # single-block KO (P4161 style)

M130.SUF_LEN = 1
SEED = 4164
HEAD_DIM = 128
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4164_cluster_ko')
P4160_REPORT = os.path.join(ROOT, 'tests', 'glm5', 'result',
                            'p4160_atlas_z15', 'report_rescan.json')
P4161_RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4161_ko_z15')
PRECHECK_NAT = 0.3
N_CTRL_PER_FAM = 2

# P4161 frozen precheck nat values (G-C0 tolerance 0.05)
P4161_NAT = {'F_cls': 2.315613031387329, 'F_evt': 6.897969722747803,
             'F_sem': 2.6301634311676025, 'F_syn_t': 2.565481662750244}

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def classify(drop):
    if drop >= 0.50:
        return 'writer'
    if drop >= 0.10:
        return 'partial'
    return 'inert'


def corrected_families():
    """44 cells with corrected family.  Ledger 13 from P4161
    report_stageB_full.json (argmax family); z15 new 31 from P4160
    families_hit[0].  Returns list of dicts (0-based block = name number)."""
    sb = json.load(open(os.path.join(P4161_RES, 'report_stageB_full.json'),
                        encoding='utf-8'))
    led_fam = {r['cell']: r['family'] for r in sb['rows']}
    rescan = json.load(open(P4160_REPORT, encoding='utf-8'))
    cells = {}
    for c in rescan['atlas_v1_cells']:
        assert c in led_fam, f'{c} missing from stageB recompute'
        l, h = int(c[1:c.index('h')]), int(c[c.index('h') + 1:])
        cells[c] = {'cell': c, 'block': l, 'head': h,
                    'family': led_fam[c], 'source': 'ledger'}
    for c, info in rescan['new_candidates_1p5'].items():
        assert c not in cells
        l, h = int(c[1:c.index('h')]), int(c[c.index('h') + 1:])
        cells[c] = {'cell': c, 'block': l, 'head': h,
                    'family': info['families_hit'][0],
                    'z_max': info['z_max'], 'source': 'z15_new'}
    assert len(cells) == 44
    return list(cells.values())


def build_clusters(cells):
    """PREREG section 4.  Returns dict name -> list of cells."""
    by = {}
    for c in cells:
        by.setdefault(c['family'], []).append(c)
    fcls = by['F_cls']
    dual = [c for c in fcls if c['cell'] in ('L31h10', 'L31h14')]
    band = [c for c in fcls if c['source'] == 'z15_new' and c['block'] >= 35]
    return {
        'FCLS_DUAL': dual,
        'FCLS_BAND': band,
        'FCLS_FULL': fcls,
        'SYNT_FULL': by['F_syn_t'],
        'SYNN_FULL': by['F_syn_n'],
        'EVT_FULL': by['F_evt'],
        'SEM_SINGLE': by['F_sem'],
    }


def build_num_backup(sg):
    plmap = {'mouse': 'mice', 'wolf': 'wolves', 'goose': 'geese'}
    plc = ['the shed', 'the yard', 'the barn', 'the field']
    texts, ys = [], []
    for i, n in enumerate(sg):
        npl = plmap.get(n, n + 's')
        p = plc[i % 4]
        texts.append(f'The keeper said that the {n} was resting in {p}.')
        ys.append(1)
        texts.append(f'The keeper said that the {npl} were resting in {p}.')
        ys.append(-1)
    return texts, ys


def fwd_ko_map(model, texts, ko_map=None):
    """Forward with multi-block KO: ko_map = {block: [heads]}, zero attention
    head slices before o_proj.  Identical numerics to p4147.fwd when ko_map
    has one block (verified in selftest)."""
    import torch as t
    nn = len(texts)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in texts]
    assert max(len(s) for s in ids_list) <= M130.FIX_W - M130.SUF_LEN
    ids, vb, pos, mask, width = M130._build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', M130.FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    ar = t.arange(nn, device='cuda')
    km = None if ko_map is None else {int(b): list(hs) for b, hs in
                                      ko_map.items()}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(M130.LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                zr = z.reshape(nn, width, -1)
                if km is not None and b in km:
                    for h in km[b]:
                        zr[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
                pp = xb + layer.self_attn.o_proj(zr)
                h2 = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h2)
                xb = pp + layer.mlp.down_proj(hh)
        fin = xb[ar][:, lp].float()
        lg = model.logits(fin.to(model.decoder.norm.weight.dtype))
    return lg.float().cpu().numpy()


def zmat_for(fam):
    if fam == 'F_cls':
        a = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                 'p4086_attnprobe', 'z_attn.npy'))
        return np.median(a, axis=0)
    return np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                'p4131_head_atlas_a', f'z_head_{fam}.npy'))


def run_selftest():
    # CPU: corrected families, cluster sizes, 0-based chain
    cells = corrected_families()
    fams = {}
    for c in cells:
        assert c['block'] == int(c['cell'][1:c['cell'].index('h')]), \
            f'{c["cell"]} block!=name (0-based violation)'
        fams.setdefault(c['family'], []).append(c['cell'])
    counts = {f: len(v) for f, v in fams.items()}
    assert counts == {'F_cls': 21, 'F_syn_t': 13, 'F_syn_n': 4,
                      'F_evt': 5, 'F_sem': 1}, counts
    cl = build_clusters(cells)
    sizes = {k: len(v) for k, v in cl.items()}
    assert sizes == {'FCLS_DUAL': 2, 'FCLS_BAND': 16, 'FCLS_FULL': 21,
                     'SYNT_FULL': 13, 'SYNN_FULL': 4, 'EVT_FULL': 5,
                     'SEM_SINGLE': 1}, sizes
    assert {c['cell'] for c in cl['FCLS_DUAL']} == {'L31h10', 'L31h14'}
    assert all(c['source'] == 'z15_new' and c['block'] >= 35
               for c in cl['FCLS_BAND'])
    assert {c['cell'] for c in cl['SEM_SINGLE']} == {'L6h27'}
    # z15 member z-values vs frozen matrix
    checked = 0
    for c in cells:
        if c['source'] != 'z15_new':
            continue
        zm = zmat_for(c['family'])
        z_at = float(zm[c['block'], c['head']])
        assert abs(z_at - c['z_max']) < 0.02, \
            f'{c["cell"]}: {z_at} vs {c["z_max"]}'
        checked += 1
    assert checked == 31, checked
    log(f'selftest CPU PASS (44 cells, families {counts}, '
        f'clusters {sizes}, 31 z-values verified)')
    # GPU smoke: fwd_ko_map single-block == p4147.fwd; multi-block works
    from kv_bf_glm9 import Engine
    model = Engine()
    texts = M141.build_frames()['T_ref']['texts'][:4]
    lg0 = fwd_ko_map(model, texts)
    lg1 = fwd_ko_map(model, texts, ko_map={31: [10]})
    lg1_ref, _, _, _ = fwd(model, texts, ko=(31, [10]))
    assert np.isfinite(lg1).all() and not np.allclose(lg0, lg1), 'KO no-op'
    assert np.allclose(lg1, lg1_ref, atol=1e-6), \
        'fwd_ko_map single-block != p4147.fwd'
    lg2 = fwd_ko_map(model, texts, ko_map={31: [10, 14], 26: [19]})
    assert np.isfinite(lg2).all() and not np.allclose(lg1, lg2), \
        'multi-block KO no-op'
    # F_syn_n backup frame forward + probe roundtrip
    import p4137_head_atlas_b as M137
    texts_n, ys_n = build_num_backup(
        [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]])
    lgn = fwd_ko_map(model, texts_n)
    assert np.isfinite(lgn).all()
    for w in (' was', ' were'):
        ids = model.tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1, f'{w!r} not single token'
    log('selftest GPU PASS (fwd_ko_map == fwd single-block; multi-block '
        'active; backup frame OK)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    import p4137_head_atlas_b as M137

    cells = corrected_families()
    clusters = build_clusters(cells)
    cand_set = {(c['block'], c['head']) for c in cells}
    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4164, 'seed': SEED, 'precheck': {}, 'families': {},
              'clusters': {}, 'singles': {}}

    # ---------- endpoint frames (identical to P4161) ----------
    hold = M137.build_holdout()
    t_evt, fam_evt = M22.build_texts()
    frames = {
        'F_syn_t': {'texts': M141.build_frames()['T_ref']['texts'],
                    'A': M29.PAST_W, 'B': M29.FUT_W},
        'F_cls': {'texts': hold['F_cls']['texts'],
                  'A': M137.ANIMALS, 'B': M137.FOODS},
        'F_syn_n': {'texts': hold['F_syn_n']['texts'],
                    'A': M29.SG_W, 'B': M29.PL_W},
        'F_sem': {'texts': [t for pair in M21.SEMANTIC_PAIRS for t in pair],
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_evt': {'texts': t_evt, 'A': M22.POS_WORDS, 'B': M22.NEG_WORDS,
                  'y_evt': np.where(fam_evt == 0, 1, -1)},
    }
    # F_syn_n primary frame -> was/were backup (PREREG s2)
    texts_n, ys_n = build_num_backup(
        [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]])
    frames['F_syn_n'] = {'texts': texts_n, 'A': [' was'], 'B': [' were'],
                         'y_backup': np.array(ys_n)}
    log('frames built (F_syn_n -> was/were backup per PREREG)')

    for f, fr in frames.items():
        fr['aid'] = [tok.encode(w, add_special_tokens=False)[0]
                     for w in fr['A']]
        fr['bid'] = [tok.encode(w, add_special_tokens=False)[0]
                     for w in fr['B']]
        lg = fwd_ko_map(model, fr['texts'])
        g = lg[:, fr['aid']].mean(1) - lg[:, fr['bid']].mean(1)
        if f == 'F_evt':
            y = fr['y_evt']
        elif f == 'F_syn_n':
            y = fr['y_backup']
        else:
            y = np.array([1, -1] * (len(g) // 2))
        nat = float(g[y == 1].mean() - g[y == -1].mean())
        fr['nat'], fr['y'] = nat, y
        fr['usable'] = abs(nat) >= PRECHECK_NAT
        report['precheck'][f] = {'nat_logit': nat, 'n_texts': len(fr['texts']),
                                 'pass': bool(fr['usable'])}
        msg = f'precheck {f}: nat={nat:+.4f} usable={fr["usable"]}'
        if f in P4161_NAT:
            d = abs(nat - P4161_NAT[f])
            report['precheck'][f]['delta_vs_p4161'] = round(d, 5)
            msg += f' |d_p4161|={d:.4f}'
        log(msg)

    # G-C0
    g_c0 = all(abs(report['precheck'][f]['nat_logit'] - v) < 0.05
               for f, v in P4161_NAT.items())
    report['G_C0_precheck_replicated'] = bool(g_c0)
    log(f'G-C0 (precheck vs P4161 frozen): {"PASS" if g_c0 else "FAIL"}')

    # ---------- per family: singles + clusters + controls ----------
    used_ctrl = set()
    for f, fr in frames.items():
        if not fr['usable']:
            report['families'][f] = {'status': 'ENDPOINT_ABSENT',
                                     'nat_logit': fr['nat']}
            log(f'{f}: endpoint absent -> singles/clusters skipped')
            continue
        texts, y, aid, bid, nat = (fr['texts'], fr['y'], fr['aid'],
                                   fr['bid'], fr['nat'])

        def drop_of(lg):
            g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
            return float((nat - (g[y == 1].mean() - g[y == -1].mean()))
                         / abs(nat))

        lg0 = fwd_ko_map(model, texts)
        fam_cells = [c for c in cells if c['family'] == f]

        # singles (corrected endpoint; fills P4161 wrong-endpoint defect)
        singles = {}
        for c in fam_cells:
            lgk = fwd_ko_map(model, texts, ko_map={c['block']: [c['head']]})
            d = drop_of(lgk)
            singles[c['cell']] = {'block': c['block'], 'head': c['head'],
                                  'drop': d, 'role': classify(d),
                                  'source': c['source']}
            log(f'{f} single {c["cell"]}: drop={d:+.3f} -> {classify(d)}')
        report['singles'][f] = singles

        # clusters belonging to this family endpoint
        fam_cluster_names = [k for k, v in clusters.items()
                             if v and v[0]['family'] == f]
        for kname in fam_cluster_names:
            members = clusters[kname]
            ko_map = {}
            for c in members:
                ko_map.setdefault(c['block'], []).append(c['head'])
            lgk = fwd_ko_map(model, texts, ko_map=ko_map)
            d = drop_of(lgk)
            ssum = float(sum(singles[c['cell']]['drop'] for c in members))
            report['clusters'][kname] = {
                'family': f, 'n_heads': len(members),
                'members': [c['cell'] for c in members],
                'drop': d, 'role': classify(d),
                'sum_single_drops': round(ssum, 4),
                'additivity_ratio': (round(d / ssum, 3) if abs(ssum) > 1e-4
                                     else None),
                'ko_map': {str(b): hs for b, hs in ko_map.items()}}
            log(f'{f} CLUSTER {kname} (n={len(members)}): drop={d:+.3f} '
                f'-> {classify(d)} | sum_single={ssum:+.3f}')

        # random same-size cluster controls (size = largest cluster of fam)
        max_kname = max((k for k in fam_cluster_names),
                        key=lambda k: len(clusters[k]))
        csize = len(clusters[max_kname])
        ctrls = {}
        for ci in range(N_CTRL_PER_FAM):
            picks = []
            while len(picks) < csize:
                b = int(rng.randint(15, 39))
                h = int(rng.randint(0, 32))
                if (b, h) in cand_set or (b, h) in used_ctrl \
                        or (b, h) in picks:
                    continue
                picks.append((b, h))
            used_ctrl.update(picks)
            ko_map = {}
            for b, h in picks:
                ko_map.setdefault(b, []).append(h)
            lgk = fwd_ko_map(model, texts, ko_map=ko_map)
            d = drop_of(lgk)
            ctrls[f'RAND_{ci}_n{csize}'] = {
                'heads': [f'L{b}h{h}' for b, h in picks],
                'drop': d, 'role': classify(d)}
            log(f'{f} ctrl RAND_{ci} (n={csize}): drop={d:+.3f} '
                f'-> {classify(d)}')
        report['families'][f] = {'controls': ctrls,
                                 'base_nat_logit': nat}

    # ---------- verdict ----------
    cl_roles = {k: v['role'] for k, v in report['clusters'].items()}
    counts = {}
    for r in cl_roles.values():
        counts[r] = counts.get(r, 0) + 1
    single_counts = {}
    for f, ss in report['singles'].items():
        for _, x in ss.items():
            single_counts[x['role']] = single_counts.get(x['role'], 0) + 1
    ctrl_max = max((x['drop'] for fr in report['families'].values()
                    for x in fr.get('controls', {}).values()), default=0.0)
    g_c2 = bool(ctrl_max < 0.10)
    report['cluster_roles'] = cl_roles
    report['single_role_counts'] = single_counts
    report['controls_max_drop'] = ctrl_max
    report['G_C2_controls_inert'] = g_c2
    report['verdict'] = ('CLUSTER_KO_'
                         f'{counts.get("writer", 0)}W_'
                         f'{counts.get("partial", 0)}P_'
                         f'{counts.get("inert", 0)}I'
                         + ('' if g_c2 else '|CTRL_FAIL')
                         + ('' if g_c0 else '|C0_FAIL'))
    report['elapsed_s'] = round(time.time() - t0, 1)

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {report["verdict"]} ({report["elapsed_s"]}s)')
    log(f'single-level: {single_counts}')
    return True


if __name__ == '__main__':
    ap = __import__('argparse').ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
