"""Register the exposed P4412, P4415, P4417 source files; no model inference."""
import itertools, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import p4429_prepare as prep
from p4429_prepare import HERE, GLM, ROOT, MODEL, read, check_write, file_sha, save
from deploy.test_archive_client import validate_plan
PARENT = HERE/'result/routine-work/run-0jj51apu'
OUT = HERE/'result/p4438'
DIRS = {4412:'color_axis',4415:'slot_axis_inject',4417:'obj_attr_edit'}

def freeze():
    check_write(OUT, 220*2**20)
    OUT.mkdir(exist_ok=True)
    prep.OUT = OUT
    snap = MODEL+'.json'
    shutil.copy2(HERE/'result/p4434'/snap,OUT/snap)
    rec=read(PARENT/'server-receipt.json')
    assert rec['readback_verified']
    ref={f['name']:f['sha256'] for f in rec['artifacts']}
    for name in ('p4413_report.json','states_glm.npz'):
        assert ref[name]==file_sha(PARENT/name)
    src={}
    for n,folder in DIRS.items():
        for path in (GLM/'result'/f'p{n}_{folder}').iterdir():
            if path.is_file() and path.suffix in ('.npz','.json','.log'):
                src[f'p{n}_'+path.name]=path
        for path in GLM.glob(f'p{n}_*'):
            if path.suffix=='.py' or 'PREREG' in path.name:src[path.name]=path
    for name in ('p4245_hierarchy_compress.py','kv_bf_glm9.py'):
        src[name]=GLM/name
    inputs={k:dict(path=v.relative_to(ROOT).as_posix(),sha256=file_sha(v),
              role='native_field' if k.endswith('.npz') else 'evidence') for k,v in src.items()}
    assert read(src['p4417_report_main.json'])['prereg_sha']==inputs['p4417_PREREG_v1.md']['sha256']
    assert read(src['p4415_report_main.json'])['anchors']['states_sha']==ref['states_glm.npz']
    meta=read(src['p4415_report_main.json'])['meta']
    groups={4412:read(src['p4412_report_main.json'])['per_sentence'],
            4415:[dict(sent=f'{e}，{p}是{c}的。',part=p,ent=e,word=c)
                  for e,p,c in itertools.product(meta['ents'],meta['parts'],meta['colors'])],
            4417:read(PARENT/'p4413_report.json')['per_sentence'][:270]}
    assert [len(x) for x in groups.values()]==[273,36,270]
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(ROOT/'models'/'hf'/MODEL/'tokenizer.json'))
    cases=[]
    for n,rows in groups.items():
        for i,r in enumerate(rows):
            ids=tok.encode(r['sent'],add_special_tokens=False).ids
            if 'tok_len' in r: assert len(ids)==r['tok_len']
            cases.append(dict(case_id=f'{n}-{i}',phase=n,column=i,text=r['sent'],
                              split='exposed',reconstructed_ids=ids))
    q=dict(cases=cases,inputs=inputs,snapshot=read(OUT/snap),
        reference=dict(run=rec['run_id'],manifest=rec['manifest_sha256'],states=ref['states_glm.npz'],report=ref['p4413_report.json']),
        limitations='Previously seen observations. IDs and snapshot reconstructed on current machine. Historical weight identity, environment and token IDs not independently certified. No new observations.')
    prep.prepare('legacy_v1','p4438_import.py',MODEL,q,[],
        'P4438 导入旧颜色谱序、双向干预和全局改色的原始观测，复用 P4413 行序',
        '按题目次序绑定来源，核对源文件与已有父档案的哈希和列数。',
        '三个旧数据源可以逐题追溯。','旧档不全、行序不符或字段损坏。',
        '273、36、270 行在对应张量中齐全。只登记技术状态，禁止推断新模型行为。',
        'colour-axis-exposed-legacy-4412-4415-4417',4438,
        dict(layers=list(range(40)),readouts=['last'],boundary='Historical P4412 states and P4415/17 post-block 39 arms; no new acquisition'),
        'All exposed, mixed historical designs','saved BF16-derived arrays and stored scores',inputs)
    plan=OUT/'legacy_v1.plan.json'
    p=read(plan)
    p['domains']=['KN']
    print(validate_plan(p))
    save(plan,p)

def main():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve()
    check_write(work,220*2**20)
    q=read(Path(os.environ['AI2050_TEST_QUESTIONS']))
    start=time.monotonic()
    entries=[]
    for name,item in q['inputs'].items():
        p=(ROOT/item['path']).resolve()
        assert p.is_relative_to(GLM) and file_sha(p)==item['sha256'] and Path(name).name==name
        shutil.copyfile(p,work/name)
        assert file_sha(work/name)==item['sha256']
        entries.append(dict(path=name,role=item['role'],retention='important'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=entries))
    dims={'p4412_states_glm.npz':(40,273,4096),'p4415_arms_states.npz':(36,4096),'p4417_raw_arms.npz':(270,4096)}
    fields={}
    for i,(file,shape) in enumerate(dims.items(),1):
        with np.load(work/file,allow_pickle=False) as d:
            fields[file]=d.files
            for k in d:
                arr=d[k]
                assert arr.shape==shape and np.isfinite(arr).all(),(file,k,arr.shape)
        dt=time.monotonic()-start
        print(f'archive {i}/3 elapsed={dt:.1f}s ETA={dt*(3-i)/i:.1f}s',flush=True)
    with (work/'case_results.jsonl').open('w',encoding='utf8') as f:
        for r in q['cases']:
            print(json.dumps(dict(r,file=next(k for k in dims if k.startswith('p'+str(r['phase'])))),ensure_ascii=False),file=f)
    save(work/'conclusion.json',dict(scope='legacy technical import only',limitations=q['limitations'],fields=fields,rows=len(q['cases'])))

if __name__=='__main__':
    if sys.argv[1:]==['freeze']:freeze()
    else:main()
