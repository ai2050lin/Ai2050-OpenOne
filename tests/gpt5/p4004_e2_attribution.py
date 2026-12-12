"""P4004 / E2: circuit-tracer attribution graphs on gemma-2-2b-it.
Question: do content (Yes/No) and format (\n) logit paths separate in
third-party attribution graphs? G-SEP: Jaccard(top16 features) between
content-logit and newline-logit source sets, per prompt, >=3/4 prompts
separated (Jaccard<=0.25) => PASS. Runs in .venv_ct, NOT main venv.
Frozen in PREREG P4004_E2_ATTRIBUTION_PREREG_v1.md."""
import hashlib
import json
import sys
import time
from pathlib import Path

OUT = Path('tests/gpt5/result/p4004_e2_attribution')
PREREG = 'research/glm5/docs/P4004_E2_ATTRIBUTION_PREREG_v2.md'
MODEL_DIR = 'models/hf/gemma-3-4b-it'
TC_DIR = 'D:/AI2050/hf_cache/gs2-4b-it-ct/transcoder_all/width_16k_l0_small'
N_LAYERS = 34
DTYPE = 'bf16'
TOP_K = 16
SEP_MAX = 0.25
COUPLED_MIN = 0.5
MAX_FEATS = 10000
BATCH_SIZE = 64
T0 = 0.0

SAE191_REF = ('models/sae/gemma-scope-2-4b-it/'
              'resid_post/layer_29_width_16k_l0_medium/params.safetensors')


def build_prompts():
    """p6c material: 2 TRUE_L1 + 2 FALSE_SIB (first two by list order)."""
    import sys
    sys.path.insert(0, 'tests/gpt5')
    import p6c_isa_expanded as p6c
    rows, _, _, _ = p6c.build_rows(smoke=False)
    true = [r for r in rows if r['ptype'] == 'TRUE_L1'][:2]
    false = [r for r in rows if r['ptype'] == 'FALSE_SIB'][:2]
    return [dict(text=r['prompt'], expect='是', gold=True) for r in true] \
        + [dict(text=r['prompt'], expect='否', gold=False) for r in false]


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_everything():
    import torch
    from circuit_tracer.transcoder import load_transcoder_set
    from circuit_tracer.replacement_model.replacement_model_nnsight import (
        NNSightReplacementModel)
    dtype = torch.bfloat16 if DTYPE == 'bf16' else torch.float32
    paths = {i: str(Path(TC_DIR) / f'layer_{i}.safetensors')
             for i in range(N_LAYERS)}
    transcoders = load_transcoder_set(
        paths,
        scan_name='mwhanna/gemma-scope-2-4b-it/transcoder_all/'
                  'width_16k_l0_small',
        feature_input_hook='mlp.hook_in',
        feature_output_hook='hook_mlp_out',
        device='cuda', dtype=dtype)
    log('transcoders loaded')
    model = NNSightReplacementModel.from_pretrained_and_transcoders(
        MODEL_DIR, transcoders, device='cuda', dtype=dtype)
    log('replacement model ready')
    return model


def top_sources(graph, model, vocab_idx, k=TOP_K):
    """Top-k source feature nodes for logit target vocab_idx.
    Returns list of dicts (layer, pos, feat, weight)."""
    import torch
    n_feat = graph.active_features.shape[0]
    n_err = model.cfg.n_layers * graph.n_pos
    n_embed = graph.n_pos
    # locate logit column
    col = None
    for j, tgt in enumerate(graph.logit_targets):
        if int(tgt.vocab_idx) == int(vocab_idx):
            col = j
            break
    if col is None:
        return None
    n_logits = len(graph.logit_targets)
    n_nodes = graph.adjacency_matrix.shape[0]
    logit_start = n_nodes - n_logits
    row = graph.adjacency_matrix[logit_start + col]
    feat_row = row[:n_feat].float().cpu()
    vals, idx = torch.topk(feat_row.abs(), min(k, n_feat))
    out = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        if v == 0.0:
            continue
        lay, pos, feat = graph.active_features[i].tolist()
        out.append(dict(layer=int(lay), pos=int(pos), feat=int(feat),
                        weight=float(feat_row[i]), act=float(
                            graph.activation_values[i])))
    return out


def jaccard(a, b):
    ka = {(x['layer'], x['feat'], x['pos']) for x in a}
    kb = {(x['layer'], x['feat'], x['pos']) for x in b}
    if not ka and not kb:
        return 0.0
    inter = len(ka & kb)
    union = len(ka | kb)
    return inter / max(union, 1)


def run_prompt(model, tok, item, smoke=False):
    import torch
    from circuit_tracer import attribute
    text = item['text']
    ids = tok.encode(text, add_special_tokens=False)
    # gemma-3-it chat prefix: <bos><start_of_turn>user\n (circuit-tracer
    # gemma_3_it convention: zero_positions=slice(0,4), asserted at input)
    ids = [2, 105, 2364, 107] + ids
    nl_id = tok.encode('\n', add_special_tokens=False)
    assert len(nl_id) == 1
    nl_id = nl_id[0]
    exp_ids = tok.encode(item['expect'], add_special_tokens=False)
    exp_id = exp_ids[0]
    log(f'prompt tokens={len(ids)} content_id={exp_id} nl_id={nl_id}')
    graph = attribute(ids, model, attribution_targets=['是', '否', '\n'],
                      max_feature_nodes=MAX_FEATS, batch_size=BATCH_SIZE,
                      verbose=True)
    log(f'graph: feats={graph.active_features.shape[0]} '
        f'logits={len(graph.logit_targets)} '
        f'adj={tuple(graph.adjacency_matrix.shape)}')
    # keep graph small in report
    src_c = top_sources(graph, model, exp_id)
    src_f = top_sources(graph, model, nl_id)
    graph.to('cpu')
    del graph
    import torch
    torch.cuda.empty_cache()
    return dict(prompt=text, expect=item['expect'],
                content_id=int(exp_id),
                content_sources=src_c, newline_sources=src_f)


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    res['frozen'] = dict(script=sha256(__file__)[:16],
                         prereg=sha256(PREREG)[:16])
    items_all = build_prompts()
    items = items_all[:1] if smoke else items_all
    model = load_everything()
    tok = model.tokenizer
    nl_probe = tok.encode('\n', add_special_tokens=False)
    assert len(nl_probe) == 1, nl_probe
    per = []
    for it in items:
        per.append(run_prompt(model, tok, it, smoke))
        log(f'prompt done: {it["text"][:40]}')
    # cross-dictionary bridge: P4003 resid_post SAE feature #191
    # decoder direction vs all transcoder decoder directions
    try:
        from safetensors.torch import load_file
        import torch as _t
        sae_p = load_file(SAE191_REF)
        d191 = sae_p['w_dec'][191, :].float()  # (2560,) feature row
        d191 = d191 / d191.norm()
        best = {}
        for i in range(N_LAYERS):
            td = load_file(str(Path(TC_DIR) / f'layer_{i}.safetensors'))
            w = td['W_dec'].float().cuda()          # (16384, 2560)
            wn = w / w.norm(dim=1, keepdim=True).clamp(min=1e-9)
            cs = wn @ d191.cuda()
            v, k = cs.max(0)
            best[i] = dict(feat=int(k.item()), cos=float(v.item()))
            del td, w, wn, cs
            _t.cuda.empty_cache()
        bridge = {i: b for i, b in best.items() if b['cos'] >= 0.3}
        res['bridge_191'] = dict(all=best, above_03=bridge)
        log(f'bridge191: {len(bridge)} layers cos>=0.3: {bridge}')
    except Exception as e:
        res['bridge_191'] = dict(error=str(e)[:200])
        log(f'bridge191 failed: {e}')

    # verdict
    fails = []
    jacs = []
    for rec in per:
        if rec['content_sources'] is None or rec['newline_sources'] is None:
            fails.append('content_or_nl_logit_missing')
            rec['jaccard'] = None
            continue
        jc = jaccard(rec['content_sources'], rec['newline_sources'])
        rec['jaccard'] = round(jc, 4)
        jacs.append(jc)
    valid = [j for j in jacs if j is not None]
    n_sep = sum(1 for j in valid if j <= SEP_MAX)
    n_coup = sum(1 for j in valid if j >= COUPLED_MIN)
    branch = []
    if len(valid) < len(per):
        branch.append('logit_missing')
    g_sep = None
    if valid:
        g_sep = dict(n_prompts=len(valid), n_separated=n_sep,
                     mean_jaccard=round(sum(valid) / len(valid), 4),
                     jaccards=[round(j, 4) for j in valid])
    if 'logit_missing' in branch:
        verdict = 'FAILED'
    elif n_coup > len(valid) // 2:
        verdict = 'COUPLED_GRAPH'
        branch.append('coupled_graph')
    elif n_sep >= (len(valid) + 1) // 2 and n_sep >= 3:
        verdict = 'G_SEP_PASS'
    elif n_sep >= (len(valid) + 1) // 2:
        verdict = 'G_SEP_MAJORITY'
        branch.append('majority_only')
    else:
        verdict = 'NO_SEPARATION'
        branch.append('no_separation')
    res['g_sep'] = g_sep
    res['branch'] = branch
    res['verdict'] = verdict
    res['per_prompt'] = per
    log(f'verdict={verdict} branch={branch} g_sep={g_sep}')
    res['fails'] = fails
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    with open(OUT / 'report.json', 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    log(f'done wall={res["wall_min"]}min verdict={res["verdict"]}')


def run_selftest():
    import torch
    # jaccard arithmetic
    a = [dict(layer=1, feat=2, pos=0), dict(layer=3, feat=4, pos=1)]
    b = [dict(layer=1, feat=2, pos=0), dict(layer=5, feat=6, pos=0)]
    assert abs(jaccard(a, b) - 1 / 3) < 1e-9
    assert jaccard([], []) == 0.0
    assert jaccard(a, a) == 1.0
    # top_sources column math on a fabricated graph-like object
    class FakeT:
        def __init__(self, v):
            self.vocab_idx = v

    class FakeG:
        pass
    g = FakeG()
    g.active_features = torch.tensor([[0, 0, 5], [1, 1, 7], [2, 0, 9]],
                                     dtype=torch.long)
    g.n_pos = 2
    g.logit_targets = [FakeT(100), FakeT(200)]
    g.activation_values = torch.tensor([1.0, 2.0, 3.0])
    # nodes: 3 feats, 2*2 err, 2 embed, 2 logits => 9
    g.adjacency_matrix = torch.zeros(9, 9)
    g.adjacency_matrix[8, 0] = -5.0   # logit#2 (vocab 200) <- feat0
    g.adjacency_matrix[8, 2] = 3.0
    g.adjacency_matrix[7, 1] = 4.0    # logit#1 (vocab 100) <- feat1

    class FakeM:
        pass
    m = FakeM()
    import types
    m.cfg = types.SimpleNamespace(n_layers=2)
    s200 = top_sources(g, m, 200, k=2)
    assert [x['feat'] for x in s200] == [5, 9], s200
    assert abs(s200[0]['weight']) == 5.0
    s100 = top_sources(g, m, 100, k=2)
    assert [x['feat'] for x in s100] == [7], s100
    assert top_sources(g, m, 999) is None
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        run_selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
