"""Registered, bounded diagnostic of physical extract observations and Qwen's natural answers."""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import fresh_flower_qwen as native
from flag_band_sources import rows, write_lines
from vaw_state_colour import checked_dir, digest, file_sha, read, save, validate_plan, runtime_identity

OUT = ROOT/'tests/gpt5/result/pigment_ph_naming_v1'
ENTRY = ROOT/'tests/gpt5/pigment_ph_qwen.py'
PH = ['1.3','2.4','7.0','8.4','10.1','13']
# Normalized observations from Thomas, Table 3. Shade modifiers are grouped; magenta and colourless stay separate.
TABLE = {
    'violet cabbage':['red','pink','purple','blue','green','yellow'],
    'beetroot':['red','red','red','magenta','green','green'],
    'turmeric powder':['purple','yellow','yellow','orange','orange','orange'],
    'henna leaves':['green','green','orange','orange','brown','brown'],
    'red hibiscus petals':['pink','pink','purple','purple','yellow','yellow'],
    'red rose petals':['orange','pink','colourless','green','yellow','yellow'],
    'four o’clock petals':['purple','purple','purple','green','green','green']}
ACTIVE = ['beetroot','turmeric powder','henna leaves']
FRAMES = [
    'A technician has a filtered water extract. The ingredient field reads "{name}" and the test solution pH field reads "{ph}". After the extract is added to this solution, what colour would you expect the liquid to look?',
    'In a notebook on plant extracts, the sample is a water extract of {name}. The solution before mixing has a recorded pH of {ph}. Predict the visible colour of the resulting liquid.']
RULE = dict(scope='Diagnostic of one published extraction experiment, source inspected before freezing. Seven materials and six solution conditions. Use all three water extracts whose specified ingredient has no hue word. Exclude violet cabbage and the three alcohol-extracted flowers from model scope; the last flower cultivar is described inconsistently. Preserve all seven observations in the reference. pH shown is rounded solution pH before mixing, solute identities covary. No independent observer panel, controlled final-mixture pH, exact specimen identity or calibration. Table 3 values are case references, not universal truth.',
    design='Two frozen question frames. Fully cross the three uncued materials and six pH values. For each frame also query each material once with pH unreported and each pH once with ingredient unreported; share the identical control answer across all matching cells. Never pool control answers as extra trials. Neither outcome labels nor chemical names for the test solution are in prompts. Distinguish pH numbers from solution identity. Record all generations, even another hue, multiple words or a non-answer.',
    scoring='Greedy full vocabulary to EOS or 12 tokens. Trim and lowercase, grey=gray, violet=purple, colorless=colourless. Also retain literal output and canonical-only scores without violet alias. Magenta is a distinct label; do not assign it to pink or purple. For each frame score full, identity-only and pH-only predictions against the same 18 observed cells; count exactly correct adjacent pairs where the reference changes and unchanged controls. Compare per ingredient; dependent cells and the two wordings never count as independent materials. No confidence claim from three material families. Discovery floor for an informative small diagnostic is 3 cue-free materials x 5 or more complete states and 2 distinct named hues per material. Broad frozen family requirement stays >=12 independent families per panel. No reserve claims or causal intervention when this capacity is missing. Freeze existing B39 green/gray groups purely as reference indices; no new discovery based on these cells.',
    fields='Store all 41 block-boundary residual vectors at the last ingredient token, last pH token and last prompt token; whole B39 gate, up, product, post-attention residual and final residual at answer start. Full generated tokens and first-token colour readouts. Control placeholders have their own token positions. CPU-backed streaming of one native BF16 CUDA layer at a time, single GPU, 2 GiB disk. Exact last-residual verifier; absent fields and wrong answers retained.')

def normalize(word):
    return {'grey':'gray','violet':'purple','colorless':'colourless'}.get(word,word)

def versions():
    files=[ENTRY,ROOT/'tests/gpt5/fresh_flower_qwen.py',ROOT/'tests/gpt5_temp/pigment_source_intake.py']
    return native.chain_versions()|{f.relative_to(ROOT).as_posix():file_sha(f) for f in files}

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='实录植物溶液色与数值状态冻结')
    source=read(OUT/'source-identity.json')
    assert source['sha256']=='1e338b76492bd808f5038471f827bf6d99be8f2e2cee2a336cb91fa659148bca'
    assert all(x['total']==0 for x in read(OUT/'history.json')['hits'][:2])
    frozen_groups=OUT.parent/'real_object_color_shared_units_v1/archived-group-members.json'
    save(OUT/'references.json',dict(source=source,table=3,solution_pH=PH,measured_before_adding_extract=[1.26,2.4,7,8.4,10.09,13],
        reference=TABLE,active_materials=ACTIVE,candidate_group_file=frozen_groups.relative_to(ROOT).as_posix(),candidate_group_sha=file_sha(frozen_groups),
        citation='Suma Bino Thomas, Plant Extracts as Natural Indicators in Acid-Base Titrations, IJCRT 6(4), 2018, Table 3, printed page 29. Factual category extraction only.'))
    tok=AutoTokenizer.from_pretrained(native.F.B.MODEL,local_files_only=True)
    qs=[]
    for frame,template in enumerate(FRAMES):
        cells=[(name,ph,'full') for name in ACTIVE for ph in PH]
        cells.extend((name,None,'ingredient-only') for name in ACTIVE)
        cells.extend((None,ph,'pH-only') for ph in PH)
        for name,ph,arm in cells:
            shown_name=name or 'an unspecified plant material'
            shown_ph=ph or 'an unreported value'
            prompt=template.format(name=shown_name,ph=shown_ph)+'\nAnswer with one English colour word only, without punctuation.'
            actual=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            seq=tok(actual,add_special_tokens=False,return_offsets_mapping=True)
            ends=[]
            for val in (shown_name,shown_ph):
                pos=actual.index(val,actual.index(prompt));end=pos+len(val)
                indices=[i for i,(a,b) in enumerate(seq.offset_mapping) if a<end and b>pos]
                assert indices;ends.append(indices[-1])
            assert ends[0]<ends[1]<len(seq.input_ids)-1
            expected=TABLE[name][PH.index(ph)] if arm=='full' else None
            case_id=f'{frame}/{arm}/{name or "_"}/{ph or "_"}'
            qs.append(dict(case_id=case_id,cohort='observed',family_id=name or 'unreported',noun=name,ph=ph,arm=arm,part='extract in test solution',
                frame=frame,position='last prompt token',source='no answer provided',card=None,color=expected,expected=expected,prompt=prompt,
                actual_input=actual,input_ids=seq.input_ids,landmarks=ends+[len(seq.input_ids)-1]))
    assert len(qs)==54 and len({tuple(r['input_ids']) for r in qs})==54
    write_lines(OUT/'questions.jsonl',qs)
    base=read(native.D/'plan.json');v=versions();sha=file_sha(OUT/'questions.jsonl')
    width=16*((max(len(q['input_ids']) for q in qs)+native.F.S.CAP+15)//16)
    selection=dict(rules=RULE,versions=v,choices=base['analysis']['selection']['choices'],width=width,
        references=file_sha(OUT/'references.json'),history=file_sha(OUT/'history.json'))
    p=base|dict(title='实测植物提取液在六档 pH 中的色词：Qwen 缺省物名与缺省状态对照',objective='物名和数值状态能否共同预测有实际颜色记录的提取液，超过任意单条线索？',
        principle=RULE['design'],criteria=RULE['scoring'],alternatives=RULE['scope'],hypothesis='合看两个输入能改善一部分实录颜色预测。',
        family_ids=['real-object-color','botanical-extract-state','single-cue-comparison'],entrypoint_sha256=file_sha(ENTRY),
        dataset=base['dataset']|dict(id='thomas2018-table3-water-extracts',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([ACTIVE,PH,FRAMES]),exposure=RULE['scope']),
        acquisition=base['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=sha,code_sha256=digest(v),
            inputs_sha256=digest([q['input_ids'] for q in qs]),environment_sha256=digest(runtime_identity()),seed=3180,
            generation=dict(script_args=['collect'],width=width,batch=8,thinking=False,max_new_tokens=native.F.S.CAP,greedy=True),
            capture=dict(layers=list(range(40)),readouts=['ingredient end','solution pH end','last prompt token'],boundary=RULE['fields'])),
        analysis=dict(method_version='qwen-real-extract-numeric-ph-word.v1',selection=selection,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field','evidence']))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qs),width,flush=True)

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='提取液自然答词与原生状态')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp)
    assert versions()==s['versions'] and file_sha(qp)==p['dataset']['content_sha256'] and file_sha(OUT/'references.json')==s['references']
    assert file_sha(OUT/'history.json')==s['history'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    references=read(OUT/'references.json');save(w/'references.json',references);save(w/'history.json',read(OUT/'history.json'))
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for key in s['versions']:z.write(ROOT/key,key)
        z.write(ROOT/references['candidate_group_file'],'candidate-group-members.json')
    print('Checking frozen Qwen3-14B snapshot',flush=True);native.F.P.checked_model_snapshot()
    basic=native.F.S.forward
    # Each hook reads the same native tensors as the established flowering-plant collector.
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(native.F.S,'BATCH',8),patch.object(native.F.S,'WIDTH',s['width']):
        model=Engine();oldblock=model.block
        full=np.empty((len(qs),41,3,5120),dtype=np.uint16)
        def forward(m,active,generated,first):
            if not first:return basic(m,active,generated,False)
            @contextmanager
            def block(b):
                with oldblock(b) as layer:
                    cursor=0;post=None
                    def coords(t):
                        batch=active[cursor:cursor+8];idx=[[s['width']-len(q['input_ids'])+j for j in q['landmarks']] for q in batch]
                        return t[torch.arange(len(batch),device=t.device)[:,None],torch.tensor(idx,device=t.device)]
                    def before(_,args):
                        nonlocal cursor
                        x=coords(args[0]);full[cursor:cursor+len(x),b]=x.contiguous().view(torch.uint16).cpu().numpy()
                        if b<39:cursor+=len(x)
                    def after_attn(_,args):
                        nonlocal post
                        post=coords(args[0])
                    def after_mlp(_,args,out):
                        nonlocal cursor
                        x=post+coords(out);full[cursor:cursor+len(x),40]=x.contiguous().view(torch.uint16).cpu().numpy();cursor+=len(x)
                    hooks=[layer.input_layernorm.register_forward_pre_hook(before)]
                    if b==39:hooks.extend([layer.post_attention_layernorm.register_forward_pre_hook(after_attn),layer.mlp.down_proj.register_forward_hook(after_mlp)])
                    try:yield layer
                    finally:
                        for hook in hooks:hook.remove()
                    assert cursor==len(active)
            with patch.object(m,'block',block):chunks=basic(m,active,generated,True)
            end=np.concatenate([c['y'][:len(c['rows'])].contiguous().view(torch.uint16).numpy() for c in chunks])
            assert np.array_equal(end,full[:,40,2]);return chunks
        try:
            with patch.object(native.F.S,'forward',forward):_,out,field=native.F.S.strict_generate(model,qs,s,w)
        finally:model.close()
    np.savez_compressed(w/'positions.npz',ids=[q['case_id'] for q in qs],hs=full,positions=[q['landmarks'] for q in qs],token_ids=[[q['input_ids'][i] for i in q['landmarks']] for q in qs])
    for q,r in zip(qs,out):
        assert r['case_id']==q['case_id']
        r.update(arm=q['arm'],ph=q['ph'],landmarks=q['landmarks'],position_field='positions.npz',full_field=field)
        word=r['output'].strip().casefold() if r['eos'] else None
        r.update(word=normalize(word),literal_correct=(word==q['expected']) if q['expected'] else None,correct=(normalize(word)==q['expected']) if q['expected'] else None)
        if q['expected'] is None:r['counterexample']=None
        elif r['correct']:r['counterexample']=None
    write_lines(w/'case_results.jsonl',out)
    summary=summarize(out)
    save(w/'conclusion.json',dict(run=read(qp.parent/'review.json')['server_run_id'],questions=len(qs),source_materials=7,model_materials=3,panels=summary,
        broad_gate=False,interventions=0,missing_reason='只有三个无色词提示的水提取材料，未达到每组十二个独立家族，未执行干预或扩大因果范围。'))
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in
        [('history.json','reproducibility'),('references.json','evidence'),('sources.zip','reproducibility'),('positions.npz','native_field'),(field,'native_field')]]))
    print(summary,flush=True)

def summarize(out):
    by={(r['frame'],r['arm'],r['noun'],r['ph']):r for r in out};summary={}
    for fr in (0,1):
        scores=[0,0,0];changed=[0,0];stable=[0,0];per={}
        for n in ACTIVE:
            before=None;per[n]=[0,0,0]
            for ph in PH:
                row=by[fr,'full',n,ph];expected=row['expected']
                answers=[row['word'],by[fr,'ingredient-only',n,None]['word'],by[fr,'pH-only',None,ph]['word']]
                for j,answer in enumerate(answers):
                    scores[j]+=answer==expected;per[n][j]+=answer==expected
                if before:
                    cnt=changed if before['expected']!=expected else stable
                    cnt[0]+=bool(before['correct'] and row['correct']);cnt[1]+=1
                before=row
        summary[str(fr)]=dict(correct_total_ingredient_ph=scores,by_material=per,correct_adjacent_switch=changed,correct_adjacent_stable=stable)
    return summary

if __name__=='__main__':(freeze if sys.argv[1]=='freeze' else collect)()
