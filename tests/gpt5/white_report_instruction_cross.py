"""Cross reported colour and requested source in the already-open white object panel."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from math import ceil
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from unittest.mock import patch
from urllib.parse import urlencode

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE = REPO/'tests/gpt5'
sys.path[:0] = [str(HERE), str(HERE.parent/'glm5'), str(REPO)]
from green_source_shape_technical import (CENTER, TOKEN_FILE, MDL, Center, Client, GpuLease,
    assert_closed, bounded_engine, checked_dir, digest, file_sha, parent_receipt, read,
    readback, save, snapshot, validate_plan, write_questions)
from deploy.test_archive_client import runtime_identity

BASE = HERE/'result'
OLD = BASE/'white_source_shape_behavior_v1'
SITES = BASE/'u6198_source_positions_v1'
SPLIT = BASE/'u6198_wording_controls_v1'
OUT = BASE/'white_report_instruction_cross_v1'
RUN = 'white-report-instruction-cross-v1'
METHOD = 'white-report-instruction-cross.v1'
SCRIPT = HERE/'white_report_instruction_cross.py'
CELLS = {'white/general':'white', 'white/recorded':'white', 'gray/general':'white', 'gray/recorded':'gray'}
BUDGET = {'technical':120, 'calibration':240, 'evaluation':360}
RULE = {
    'prediction':'Same white-reference object: general knowledge gives white under both reports; recorded instruction follows white or gray.',
    'behavior':'Unrestricted greedy decoding, 12 token cap, EOS required; exact lowercase expected word after trimming surrounding whitespace. Both frames separately require at least 75 percent correct in EACH cell AND at least 75 percent of families entirely correct in all four cells. Freeze 12 calibration then 22 distinct previously exposed objects. Do not open evaluation on calibration failure.',
    'technical':'First complete original 16-row batch with both arms, both frames and at least one replayable calibration family; reproduce all 16 original complete sequences and EOS flags, plus bitwise G/U/A at three sites for all overlapping archived cases and 42 units. No partial-pass admission.',
    'capture':'B36 pre-down A across full width and three positions at first prediction only. Also raw G/U/A for the 42 prior frozen unit indices. Descriptive; comparisons of native effects require previous mechanism gates separately.',
    'bounds':'Opened white panel, two archived wordings; no generalization to new objects, grey objects or other colours. All counterexamples and partial tokens retained. Untouched confirmations and private lockboxes excluded.'}


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def search():
    cli = Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(Center(CENTER, TOKEN_FILE))
    matches = {}
    for key, term in [('method', METHOD), ('q','U6198'), ('q','档案颜色'), ('q','来源指令'), ('q','选源')]:
        hit = cli.request('/runs?'+urlencode({key:term, 'limit':100}))
        matches[term] = {'total':hit['total'], 'runs':[(r['id'],r['plan']['title']) for r in hit['items']]}
    parents = {}
    for folder, names in [(OLD,('questions.jsonl','case_results.json','protocol.json')),
                          (SITES,('material-capacity.json','B36-sites.npz','conclusion.json')),
                          (SPLIT,('roster.json',))]:
        parents[folder.name] = parent_receipt(cli,folder,names)
    assert all(p['status']=='current_center_verified' for p in parents.values())
    proof = {'matches':matches, 'parents':parents}
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',proof)
    print('Checked centre matches and three verified private parents.',flush=True)


def register():
    proof = read(OUT/'centre-search.json')
    cli = Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    previous = rows(OLD/'questions.jsonl')
    originals = {(r['family_id'],r['frame'],r['arm']):r for r in previous}
    roster = read(SPLIT/'roster.json')
    stages = {fid:stage for stage in ['calibration','evaluation'] for fid in roster[stage]}
    assert len(stages)==34 and len(roster['calibration'])==12 and len(roster['evaluation'])==22
    questions = []
    for r in read(SITES/'material-capacity.json')['crossed_rows']:
        cell = r['cell']
        if cell not in CELLS:
            continue
        general = cell.endswith('/general')
        source_arm = 'recall' if general else ('copy' if cell.startswith('white/') else 'foil')
        base = originals[r['family_id'],r['frame'],source_arm]
        diffs = [i for i,(a,b) in enumerate(zip(r['input_ids'],base['input_ids'])) if a!=b]
        assert len(r['input_ids'])==len(base['input_ids']) and len(diffs)==int(general)
        if general:
            assert not r['sources'] and base['noun_span'][-1]<diffs[0]<base['attribute_position']
        else:
            assert r['sources'] and r['prompt']==base['prompt']
        cid = base['case_id']+'-'+cell.split('/')[0] if general else base['case_id']
        questions.append(base|r|{'case_id':cid,'expected':CELLS[cell],'stage':stages[r['family_id']],
                                 'origin':'new' if general else 'archived'})
    assert len(questions)==len({r['case_id'] for r in questions})==272
    counts = Counter((r['family_id'],r['frame']) for r in questions)
    assert len(counts)==68 and set(counts.values())=={4}
    with np.load(SITES/'B36-sites.npz') as ref:
        ids = set(ref['ids'].tolist())
    technical = next(previous[i:i+16] for i in range(0,len(previous),16)
                     if len(previous[i:i+16])==16 and
                     {(r['arm'],r['frame']) for r in previous[i:i+16] if r['family_id'] in roster['calibration']
                      and r['case_id'] in ids} >= {(a,f) for a in ('copy','foil') for f in (0,1)})
    write_questions(OUT/'questions.jsonl',questions)
    write_questions(OUT/'technical-questions.jsonl',technical)
    proto = read(OLD/'protocol.json')
    spec = proto['acquisition']
    assert snapshot(MDL)==spec['model_snapshot'] and file_sha(MDL/'tokenizer.json')==spec['tokenizer_sha256']
    src = file_sha(SCRIPT)
    material = file_sha(OUT/'questions.jsonl')
    sel = dict(rules=RULE,budgets_seconds=BUDGET,parents=proof['parents'],split={k:roster[k] for k in BUDGET if k!='technical'},
               technical_questions=file_sha(OUT/'technical-questions.jsonl'),technical_ids=[r['case_id'] for r in technical])
    proto.update(title='白色物体的档案颜色与选源指令四格交叉',objective=RULE['prediction'],
        hypothesis='For otherwise identical prompts a mismatching gray report is ignored under both general-knowledge wordings.',
        principle='Keep the original object, wording, tokenizer and decoder; cross the stated report with the original instruction.',
        alternatives='The typed report may override the requested source, or only one wording may allow recall.',
        criteria=RULE['behavior'],entrypoint_sha256=src,execution_args=['worker'],
        dataset=proto['dataset']|dict(id=RUN,revision='v1',case_count=len(questions),content_sha256=material,
            questions_file_sha256=material,split_manifest_sha256=digest(sel['split']),exposure=RULE['bounds']),
        acquisition=spec|dict(questions_file_sha256=material,entrypoint_sha256=src,code_sha256=src,
            inputs_sha256=digest([r['input_ids'] for r in questions]),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[36],readouts=['noun last','actual attribute','before answer'],boundary=RULE['capture'])),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=src,scoring_sha256=digest(RULE),
            required_artifact_roles=['case_results','questions','results','protocol','script','log','reproducibility']))
    validate_plan(proto)
    assert proof['matches'][METHOD]['total']==0 and not (OUT/'registration.json').exists()
    assert cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    pre = cli.preflight(proto)
    save(OUT/'protocol.json',proto)
    save(OUT/'preflight.json',pre)
    reg = cli.start(pre,RUN,'new_acquisition','复用原有记录指令两格，仅补两格常识指令与明确色报告的组合。','')
    assert reg['plan_sha']==digest(proto)
    save(OUT/'registration.json',reg)
    print('Frozen 34 open objects and two wordings; two cells acquired conditionally.',flush=True)


@contextmanager
def capture_first(model, questions, units, native):
    original = model.block

    @contextmanager
    def with_hooks(index):
        with original(index) as layer:
            if index!=36:
                yield layer
                return
            cursor = 0
            parts = {}

            def observe(key,value):
                nonlocal cursor
                batch = questions[cursor:cursor+16]
                positions = [[96-len(q['input_ids'])+s for s in
                              (q['noun_span'][-1],q['attribute_position'],len(q['input_ids'])-1)] for q in batch]
                t = model.t
                matrix = value[t.arange(len(batch),device=value.device)[:,None],t.tensor(positions,device=value.device)]
                parts[key] = matrix[:,:,units].float().cpu().numpy()
                if key=='A':
                    full = matrix.contiguous().view(t.uint16).cpu().numpy()
                    for j,q in enumerate(batch):
                        native[q['case_id']] = (np.stack([parts[k][j] for k in ('G','U','A')],axis=-1),full[j].copy())
                    parts.clear()
                    cursor += len(batch)

            handles = [layer.mlp.gate_proj.register_forward_hook(lambda mod,args,y:observe('G',y)),
                       layer.mlp.up_proj.register_forward_hook(lambda mod,args,y:observe('U',y)),
                       layer.mlp.down_proj.register_forward_pre_hook(lambda mod,args:observe('A',args[0]))]
            try:
                yield layer
                assert cursor==len(questions)
            finally:
                for handle in handles:
                    handle.remove()
    with patch.object(model,'block',with_hooks):
        yield


def measure(stage):
    from contextlib import nullcontext
    import torch
    from kv_bf_q14 import Engine
    import object_color_source_transfer as native_forward
    start = monotonic()
    spec = read(OUT/'protocol.json')
    assert file_sha(SCRIPT)==spec['entrypoint_sha256'] and digest(spec)==read(OUT/'registration.json')['plan_sha']
    assert file_sha(OUT/'questions.jsonl')==spec['dataset']['questions_file_sha256']
    assert file_sha(OUT/'technical-questions.jsonl')==spec['analysis']['selection']['technical_questions']
    q = rows(OUT/'technical-questions.jsonl') if stage=='technical' else [
        r for r in rows(OUT/'questions.jsonl') if r['stage']==stage and r['origin']=='new']
    q = [r|{'cohort':stage} for r in q]
    old = {r['case_id']:r for r in read(OLD/'case_results.json')}
    ref = np.load(SITES/'B36-sites.npz')
    units = ref['units'].tolist()
    print(f'{stage}: 0/{len(q)} loading BF16, max {BUDGET[stage]} seconds.',flush=True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    with GpuLease(), torch.inference_mode(), patch.multiple(native_forward,WIDTH=96,BATCH=16):
        m = bounded_engine(Engine)()
        try:
            eos = m.model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos,int) else set(eos)
            generated = {r['case_id']:[] for r in q}
            done = set()
            active = list(q)
            native = {}
            for step in range(12):
                with capture_first(m,active,units,native) if step==0 else nullcontext():
                    chunks = native_forward.forward(m,active,generated,False)
                for chunk in chunks:
                    for r,token in zip(chunk['rows'],m.logits(chunk['y'].cuda()).argmax(-1).tolist()):
                        cid = r['case_id']
                        generated[cid].append(token)
                        if token in eos:
                            done.add(cid)
                if step==0:
                    assert set(native)==set(generated)
                    np.savez_compressed(OUT/(stage+'-B36.npz'),ids=list(generated),units=units,
                        GUA=np.stack([native[c][0] for c in generated]),A_bf16=np.stack([native[c][1] for c in generated]))
                    native.clear()
                actual = []
                for r in q:
                    cid = r['case_id']
                    tokens = generated[cid]
                    output = m.tok.decode(tokens[:-1] if cid in done else tokens,skip_special_tokens=False)
                    actual.append(dict(case_id=cid,output=output,eos=cid in done,tokens=tokens))
                save(OUT/(stage+'-outputs.json'),actual)
                print(f'{stage}: step {step+1}/12, EOS {len(done)}/{len(q)}, elapsed {monotonic()-start:.1f}s',flush=True)
                active = [r for r in active if r['case_id'] not in done]
                if not active:
                    break
        finally:
            m.close()
    if stage=='technical':
        identical = sum((r['tokens'],r['eos'],r['output'])==(old[r['case_id']]['tokens'],old[r['case_id']]['eos'],old[r['case_id']]['output']) for r in actual)
        ref_ids = ref['ids'].tolist()
        with np.load(OUT/(stage+'-B36.npz')) as obs:
            matches = {c:bool(np.array_equal(obs['GUA'][j],ref['GUA'][ref_ids.index(c)])) for j,c in enumerate(obs['ids'].tolist()) if c in ref_ids}
        result = dict(passed=identical==16 and bool(matches) and all(matches.values()),exact_text_and_ids=identical,
                      native_by_case=matches,outputs=len(actual))
    else:
        result = score(stage,actual,old)
    ref.close()
    save(OUT/(stage+'-gate.json'),result)


def score(stage,actual,old):
    new = {r['case_id']:r for r in actual}
    old = dict(old)
    panel = []
    for q in rows(OUT/'questions.jsonl'):
        if q['stage']!=stage:
            continue
        r = (new if q['origin']=='new' else old)[q['case_id']]
        panel.append({k:q[k] for k in ('case_id','family_id','noun','frame','cell','origin','expected')}|
                     {k:r[k] for k in ('output','eos','tokens')}|
                     {'correct':r['eos'] and r['output'].strip()==q['expected']})
    details = {}
    n = len({r['family_id'] for r in panel})
    assert n=={'calibration':12,'evaluation':22}[stage] and len(panel)==8*n
    for frame in (0,1):
        part = [r for r in panel if r['frame']==frame]
        cells = {c:sum(r['correct'] for r in part if r['cell']==c) for c in CELLS}
        joint = n-len({r['family_id'] for r in part if not r['correct']})
        threshold = ceil(.75*n)
        details[str(frame)] = dict(cells=cells,joint=joint,families=n,minimum=threshold,passed=min(joint,*cells.values())>=threshold)
    save(OUT/(stage+'-panel.json'),panel)
    return dict(passed=all(d['passed'] for d in details.values()),frames=details,
                counterexamples=[r for r in panel if not r['correct']])


def execute():
    spec = read(OUT/'protocol.json')
    assert digest(spec)==read(OUT/'registration.json')['plan_sha'] and spec['entrypoint_sha256']==file_sha(SCRIPT)
    gates = {}
    for stage,limit in BUDGET.items():
        log = OUT/(stage+'.log')
        gate = OUT/(stage+'-gate.json')
        if not gate.exists():
            if log.exists():
                raise RuntimeError('Prior process has a log; inspect it before resuming')
            with log.open('x',encoding='utf-8') as stream:
                try:
                    result = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'worker',stage],
                                            stdout=stream,stderr=subprocess.STDOUT,timeout=limit)
                    failure = f'worker exit {result.returncode}'
                except subprocess.TimeoutExpired:
                    failure = f'wall clock cap {limit} seconds'
            if not gate.exists():
                save(gate,dict(passed=False,execution_failure=failure))
        gates[stage] = read(gate)
        print(stage, {k:v for k,v in gates[stage].items() if k not in ('counterexamples','native_by_case')},flush=True)
        if not gates[stage]['passed']:
            break
    save(OUT/'conclusion.json',dict(gates=gates,unrun=[s for s in BUDGET if s not in gates],
         intervention=False,scope='Previously opened white discovery objects only.'))


if __name__=='__main__':
    checked_dir(OUT,512*2**20,operation='白色档案与指令交叉实验')
    if sys.argv[1]=='worker':
        measure(sys.argv[2])
    else:
        {'search':search,'register':register,'execute':execute}[sys.argv[1]]()
