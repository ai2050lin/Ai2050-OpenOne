# -*- coding: utf-8 -*-
"""P4037: blind test of the G-M6 conjunction (closed = durable x
situational) on 7 NEW classes with real forwards; adjudicated against
the P4035 lexical-overlap asymmetry. INV1 formula identical to
P4030/P4031 (L34 width-2 readout, GLM4-9B).
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'tests/glm5/result/p4037_blind'
OUT.mkdir(parents=True, exist_ok=True)
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
REP30 = SRC30 / 'report_main.json'
N_LAYERS = 40
L = 34
BATCH = 32

NEW = {
    '卧室家具': {'g': '家具', 'b2': '耐用', 'b4': '情境功能',
                'entities': ['双人床', '衣柜', '床头柜']},
    '藤制家具': {'g': '家具', 'b2': '耐用', 'b4': '结构构造',
                'entities': ['藤椅', '藤凳', '藤沙发']},
    '水上交通工具': {'g': '交通工具', 'b2': '耐用', 'b4': '情境功能',
                    'entities': ['轮船', '游艇', '皮划艇']},
    '机动车辆': {'g': '交通工具', 'b2': '耐用', 'b4': '结构构造',
                'entities': ['轿车', '卡车', '公交车']},
    '办公文具': {'g': '文具', 'b2': '耐用', 'b4': '情境功能',
                'entities': ['订书机', '回形针', '文件夹']},
    '书写工具': {'g': '文具', 'b2': '耐用', 'b4': '结构构造',
                'entities': ['钢笔', '圆珠笔', '毛笔']},
    '辛香料': {'g': '调味品', 'b2': '消耗', 'b4': '结构构造',
              'entities': ['花椒', '八角', '桂皮']},
}
C2G_OLD = {'上衣': '服装', '裤子': '服装', '裙子': '服装', '帽子': '服装',
           '厨房电器': '家电', '清洁电器': '家电', '影音电器': '家电',
           '制冷电器': '家电', '弦乐器': '乐器', '管乐器': '乐器',
           '键盘乐器': '乐器', '打击乐器': '乐器'}
PRED_CLOSED = ['卧室家具', '水上交通工具', '办公文具']
PRED_DECOUPLED = ['藤制家具', '机动车辆', '书写工具', '辛香料']
DISCRIM = ['卧室家具', '水上交通工具', '办公文具']

LOGF = OUT / ('smoke_log.txt' if '--smoke' in sys.argv else 'run_log.txt')
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_sentences():
    S = {}
    for c, d in NEW.items():
        g = d['g']
        for e in d['entities']:
            S[f'Q0ISA|{e}|{c}'] = f'{e}是一种{c}。'
            S[f'Q0BASE|{e}|{e}'] = f'{e}是一种{e}。'
        S[f'CISA|{c}|{g}'] = f'{c}是一种{g}。'
        S[f'CBASE|{c}|{c}'] = f'{c}是一种{c}。'
    return S


def build_materials():
    S = build_sentences()
    assert len(S) == 56, len(S)
    mat = {'NEW': NEW, 'sentences': S, 'pred_closed': PRED_CLOSED,
           'pred_decoupled': PRED_DECOUPLED, 'discrim': DISCRIM,
           'prereg': 'PREREG_v1.md'}
    raw = json.dumps(mat, ensure_ascii=False, sort_keys=True).encode('utf-8')
    mat['sha256'] = hashlib.sha256(raw).hexdigest()
    return mat


def capture_states(model, seqs_ids):
    t = model.t
    pad = model.tok.pad_token_id
    st_all = []
    with t.no_grad():
        for st in range(0, len(seqs_ids), BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            log(f'packet {st // BATCH + 1}')
    return np.concatenate(st_all, axis=1)


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def selftest():
    log('selftest: begin')
    a = np.array([1.0, 0.0, 0.0]); b = np.array([0.0, 1.0, 0.0])
    assert abs(cos(a, b)) < 1e-12 and abs(cos(a, a) - 1) <= 2e-12
    assert abs(cos(unit(a + b), a) - 0.7071) < 1e-3
    log('selftest1 (cos/unit) PASS')
    mat = build_materials()
    S = mat['sentences']
    tok = __import__('transformers').AutoTokenizer.from_pretrained(
        'models/hf/glm4-9b-chat-hf', local_files_only=True,
        trust_remote_code=True)
    for k, st in S.items():
        parts = k.split('|')
        assert st == f'{parts[1]}是一种{parts[2]}。', (k, st)
        ids = tok.encode(st, add_special_tokens=False)
        assert tok.decode([ids[-1]]) == '。'
        assert ids[-2] != ids[-1], k
    for c, d in NEW.items():
        assert len(d['entities']) == 3
        conj = '闭合' if (d['b2'] == '耐用' and d['b4'] == '情境功能') else '解耦'
        pred = '闭合' if c in PRED_CLOSED else '解耦'
        assert conj == pred, (c, conj, pred)
    log('selftest2 (materials/coding) PASS')
    assert (SRC24 / 'materials.json').exists() and \
        (SRC24 / 'states_all_layers.npy').exists()
    assert (SRC30 / 'materials.json').exists() and \
        (SRC30 / 'states_new39.npy').exists() and REP30.exists()
    r30 = json.loads(REP30.read_text(encoding='utf-8'))
    assert len(r30['cos_inv1_per_class']) == 12
    log('selftest3 (frozen sources) PASS')
    json.dump({'sha256': mat['sha256']},
              open(OUT / 'selftest_sha.json', 'w', encoding='utf-8'))
    log('selftest: ALL PASS')


def compute_inv1(Sm, S24, S30, e2c24, classes, new=True):
    inv1, nr = {}, {}
    for c in classes:
        if new:
            ce = NEW[c]['entities']
            eo = np.mean([Sm[f'Q0ISA|{e}|{c}'] - Sm[f'Q0BASE|{e}|{e}']
                          for e in ce], axis=0)
            oc = Sm[f'CISA|{c}|{NEW[c]["g"]}'] - Sm[f'CBASE|{c}|{c}']
        else:
            ce = sorted(e for e, cc in e2c24.items() if cc == c)
            eo = np.mean([S24[f'Q0ISA|{e}'] - S24[f'Q0BASE|{e}']
                          for e in ce], axis=0)
            oc = S30[f'CISA|{c}|{C2G_OLD[c]}'] - S30[f'CBASE|{c}|{c}']
        inv1[c] = cos(unit(eo), unit(oc))
        nr[c] = float(np.linalg.norm(oc) / max(np.linalg.norm(eo), 1e-12))
    return inv1, nr


def old_consistency(S24, S30, e2c24, subset=None):
    rep30 = json.loads(REP30.read_text(encoding='utf-8'))
    olds = subset or list(C2G_OLD)
    inv1, _ = compute_inv1(None, S24, S30, e2c24, olds, new=False)
    diff = max(abs(inv1[c] - rep30['cos_inv1_per_class'][c]) for c in olds)
    return inv1, float(diff)


def main(smoke=False):
    t0 = time.time()
    mat = build_materials()
    json.dump(mat, open(OUT / 'materials.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    h = hashlib.sha256((OUT / 'materials.json').read_bytes()).hexdigest()
    log(f'materials sha256={h}')
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        keep = ['卧室家具', '藤制家具']
        keep_e = [e for c in keep for e in NEW[c]['entities']]
        keys = [k for k in keys if k.split('|')[1] in keep_e
                or k.split('|')[1] in keep]
    from kv_bf_glm9 import Engine
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False) for k in keys]
    log(f'forward {len(seqs)} sentences (smoke={smoke})')
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    Sm = {k: states[L, i] for i, k in enumerate(keys)}
    if not smoke:
        np.save(OUT / 'states_new56.npy', states)

    mat24 = json.loads((SRC24 / 'materials.json').read_text(encoding='utf-8'))
    st24 = np.load(SRC24 / 'states_all_layers.npy')
    keys24 = sorted(mat24['sentences'].keys())
    S24 = {k: st24[L, i] for i, k in enumerate(keys24)}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(encoding='utf-8'))
    st30 = np.load(SRC30 / 'states_new39.npy')
    keys30 = sorted(mat30['sentences'].keys())
    S30 = {k: st30[L, i] for i, k in enumerate(keys30)}
    e2c24 = {p['e']: p['c'] for p in mat24['pairs']}

    # consistency (G-P3)
    cons_subset = ['上衣', '弦乐器'] if smoke else list(C2G_OLD)
    inv1_old, cons_diff = old_consistency(S24, S30, e2c24, cons_subset)
    log(f'consistency max diff ({len(cons_subset)} classes) = {cons_diff:.2e}')
    g_p3 = bool(cons_diff < 1e-3)

    # new classes
    new_classes = ['卧室家具', '藤制家具'] if smoke else list(NEW)
    inv1_new, nr = compute_inv1(Sm, None, None, None, new_classes, new=True)
    for c in new_classes:
        log(f'INV1[{c}] = {inv1_new[c]:.4f}  (norm_ratio {nr[c]:.2f}, '
            f'pred M6={"闭合" if c in PRED_CLOSED else "解耦"})')
    degenerate = [c for c in new_classes
                  if nr[c] < 0.5 or nr[c] > 2.5]
    if smoke:
        report = {'smoke': 'ok', 'inv1_subset': inv1_new,
                  'consistency_subset_diff': cons_diff,
                  'elapsed_s': round(time.time() - t0, 1)}
        json.dump(report, open(OUT / 'report_smoke.json', 'w',
                               encoding='utf-8'), ensure_ascii=False, indent=1)
        log('smoke PASS')
        return

    hi_ok = [c for c in PRED_CLOSED if inv1_new[c] >= 0.45]
    lo_ok = [c for c in PRED_DECOUPLED if inv1_new[c] <= 0.40]
    viol = (len(PRED_CLOSED) - len(hi_ok)) + (len(PRED_DECOUPLED) - len(lo_ok))
    g_p1 = 'PASS' if viol == 0 else ('PARTIAL' if viol == 1 else 'FAIL')
    disc_vals = [inv1_new[c] for c in DISCRIM]
    if all(v >= 0.45 for v in disc_vals):
        adjud = 'CONJ_WINS_OVERLAP_REJECTED'
    elif all(v <= 0.40 for v in disc_vals):
        adjud = 'OVERLAP_WINS_CONJ_RELABEL'
    else:
        adjud = 'SPLIT'
    verdict = f'M6_BLIND_PREDICT_{g_p1}' if g_p3 else 'G_P3_FAILED_INVALID'
    report = {'meta': {'phase': 4037, 'n_sentences': 56, 'L': L,
                       'materials_sha256': h, 'elapsed_s': round(time.time() - t0, 1)},
              'inv1_new': inv1_new, 'norm_ratio': nr,
              'degenerate': degenerate,
              'consistency_max_diff': cons_diff,
              'consistency_inv1_old': inv1_old,
              'gates': {'G-P3': g_p3, 'G-P1': g_p1,
                        'hi_ok': hi_ok, 'lo_ok': lo_ok, 'violations': viol},
              'adjudication': adjud, 'verdict': verdict}
    json.dump(report, open(OUT / 'report_main.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'g_p3={g_p3} g_p1={g_p1} adjudication={adjud} verdict={verdict} '
        f'elapsed={time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = sys.argv
    if '--stage' not in ap:
        print('usage: --stage selftest|smoke|main [--smoke]'); sys.exit(1)
    stage = ap[ap.index('--stage') + 1]
    {'selftest': selftest, 'smoke': lambda: main(smoke=True),
     'main': lambda: main(smoke=False)}[stage]()
