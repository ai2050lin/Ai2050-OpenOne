"""Build immutable inputs and validate the real archive plan before any execution."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import runtime_identity, save, file_sha, digest, validate_plan
from deploy.storage_policy import check_write
HERE = ROOT/'tests'/'gpt5'
OUT = HERE/'result'/'p4429'
GLM = ROOT/'tests'/'glm5'
MODEL = 'glm4-9b-chat-hf'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def prepare(tag, script, model, questions, args, headline, principle, hypothesis, alternatives,
            criteria, family, seed, capture, exposure, precision, dependencies=None):
    snap=read(OUT/(model+'.json'))
    folder=ROOT/'models'/'hf'/model
    assert all((folder/f).stat().st_mtime <= (OUT/(model+'.json')).stat().st_mtime for f in snap['hashes'])
    q=OUT/(tag+'.questions.json')
    plan=OUT/(tag+'.plan.json')
    if q.exists() and read(q)!=questions:
        raise ValueError('new question version required')
    save(q,questions)
    entry=file_sha(HERE/script)
    identity=dict(questions_file_sha256=file_sha(q),entrypoint_sha256=entry)
    cases=questions['cases']
    a=dict(model_id=model,model_snapshot=snap['model_snapshot'],tokenizer_sha256=snap['tokenizer_sha256'],
           inputs_sha256=digest(cases),code_sha256=digest([entry,dependencies]),environment_sha256=digest(runtime_identity()),
           precision=precision,seed=seed,generation=dict(script_args=args,sampling=False,new_tokens=0),capture=capture,**identity)
    d=dict(id=family,revision=tag,questions_file_sha256=file_sha(q),content_sha256=digest(questions),case_count=len(cases),exposure=exposure,
           split_manifest_sha256=digest([[r['case_id'],r['split']] for r in cases]))
    analysis=dict(method_version=tag,code_sha256=entry,scoring_sha256=digest([entry,criteria]),
                  selection=dict(exposure=exposure,parameters=questions.get('design',{})),
                  required_artifact_roles=['native_field' if tag=='legacy_v1' else 'case_results'])
    p=dict(schema='research_test_plan.v1',kind='real',title=headline,objective=headline,principle=principle,
           hypothesis=hypothesis,alternatives=alternatives,criteria=criteria,domains=['KN','GR'],
           family_ids=[family],dataset=d,acquisition=a,analysis=analysis,execution_args=args,**identity)
    print(tag,len(cases),validate_plan(p),flush=True)
    if plan.exists() and read(plan)!=p and 'questions_file_sha256' in read(plan)['dataset']:
        raise ValueError('plan already frozen under this tag')
    save(plan,p)

def legacy():
    a=GLM/'result'/'p4413_part_state_slots'
    b=GLM/'result'/'p4426_selective_bind_edit'
    raw=read(a/'report_main.json')
    reg=read(b/'arms_reg.json')
    sources={'states_glm.npz':a/'states_glm.npz','raw_arms.npz':b/'raw_arms.npz',
             'p4413_report.json':a/'report_main.json','p4426_report.json':b/'report_main.json',
             'arms_reg.json':b/'arms_reg.json','p4426.log':b/'console.log','kv_bf_glm9.py':GLM/'kv_bf_glm9.py'}
    for n in (4413,4425,4426,4427):
        for f in GLM.glob(f'p{n}_*'):
            if f.suffix=='.py' or 'PREREG' in f.name:
                sources[f.name]=f
    sources['p4427_report.json']=GLM/'result/p4427_families_heldout_comp/report_main.json'
    sources['p4425_report.json']=GLM/'result/p4425_part_interaction_deep/report_main.json'
    inputs={k:dict(path=v.relative_to(ROOT).as_posix(),sha256=file_sha(v),role='native_field' if k.endswith('.npz') else 'evidence') for k,v in sources.items()}
    assert inputs['states_glm.npz']['sha256'].startswith('0faed5d4')
    for n in (4425,4426,4427):
        assert read(sources[f'p{n}_report.json'])['prereg_sha']==inputs[f'p{n}_PREREG_v1.md']['sha256']
    cases=[dict(case_id=f'grid-{i}',text=r['sent'],split='exposed',group=r['kind']) for i,r in enumerate(raw['per_sentence'])]
    cases.extend(dict(case_id=f'query-{i}',text=s,split='exposed',item=reg['items'][i//2]) for i,s in enumerate(reg['queries']))
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(ROOT/'models'/'hf'/MODEL/'tokenizer.json'))
    for i,r in enumerate(cases):
        r['reconstructed_ids']=tok.encode(r['text'],add_special_tokens=False).ids
        if i<378:
            assert len(r['reconstructed_ids'])==raw['per_sentence'][i]['tok_len']
    questions=dict(cases=cases,inputs=inputs,snapshot=read(OUT/(MODEL+'.json')),
        limitations='Previously exposed. The current model files are hashed for provenance; original GPU environment, weight identity and token IDs cannot be independently certified from historical reports. Not a new forward or a blinded replication.')
    prepare('legacy_v1','p4429_import.py',MODEL,questions,[],
        'P4429 首次归档本地 P4413 原场和 P4426 双查询观测，历史导入，无新前向',
        '保留原始文件和曝光状态，按序绑定原场列与原问题，校验原 SHA 与行数。',
        '本地存在可逐行追溯的旧材料、状态与五色分数。','历史缺件、行序或散列不符。',
        '378 条单句及锚、34 条双部分查询、标识及形状一致，历史精度和身份缺口不补造。',
        'part-colour-legacy-glm',4429,dict(layers=list(range(40)),readouts=['last'],boundary='import of saved post-block states and five-colour logits only'),
        'P4413/P4426 all exposed; archive historical artifacts only','preserved original BF16-derived files',inputs)

if __name__=='__main__':
    check_write(OUT,2**20)
    legacy()
