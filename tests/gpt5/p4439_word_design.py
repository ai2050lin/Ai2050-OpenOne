"""Freeze the bilingual wording, provenance, effect size, arms and limits before acquisition."""
from p4429_prepare import HERE, ROOT, read, save, check_write, file_sha, digest
from deploy.test_archive_client import runtime_identity,validate_plan
from tools.power_analysis import check_phase
from tokenizers import Tokenizer
from pathlib import Path
import shutil,sys,re
D=HERE/'result/p4439'
MODEL='Qwen3-14B'
FRAMES=[
 ('Name the usual color in one English word.\nObject:\n','\nColor:'),
 ('What color is the following object typically? Give one English word.\n','\nThe answer is "'),
 ('Fill in the typical color of this object in English.\nObject name:\n','\nTypical color: "'),
 ('Describe the usual appearance of the following object.\n','\nThe most typical color of this object is'),
 ('Item:\n','\nUnder ordinary daylight, this object is usually'),
 ('Give the usual color of this item as one English word.\nItem:\n','\nAnswer:')
]
PARTS=[
 ('watermelon','outer rind of a ripe fruit','green'),('watermelon','flesh of a typical ripe fruit','red'),
 ('watermelon','fully mature seeds of a seeded variety','black'),
 ('banana','peel when ripe','yellow'),('banana','peel when unripe','green'),('banana','flesh when peeled','white'),
 ('lemon','outer peel when ripe','yellow'),('lemon','outer peel when unripe','green'),
 ('cucumber','outer skin of a typical fruit','green'),('tomato','outer skin when ripe','red'),
 ('tomato','outer skin when unripe','green'),('coconut','flesh of a ripe fruit','white'),
 ('coconut','fibrous husk of a mature dry fruit','brown'),('pineapple','flesh of a ripe fruit','yellow')]
def source(d,name):
    par=read(d/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    assert next(x['sha256'] for x in par['artifacts'] if x['name']==name)==file_sha(d/name)
    return dict(run=par['run_id'],sha=file_sha(d/name))
def freeze(tag,stage):
    check_write(D,4*2**30)
    assert stage in ('pilot','main')
    docs={'names':source(D/'material','names.json'),'units':source(D.parent/'p4438/paired','conclusion.json'),
          'tokens':source(D.parent/'routine-work/run-zun81ecs','protocol.json')}
    items=read(D/'material/names.json')
    cols=items['colors']
    ref=read(D.parent/'routine-work/run-zun81ecs/protocol.json')
    choice=ref['analysis']['selection']['choices']
    assert ref['analysis']['selection']['colors']==cols
    snap=read(D.parent/'p4434'/(MODEL+'.json'))
    from shared.dist_protocol.natural_register_runner import PATTERNS
    import hashlib,json
    directory=ROOT/'models/hf'/MODEL
    items0={p.name:p for pattern in PATTERNS for p in directory.glob(pattern) if p.is_file()}
    for name,p in items0.items():
        if name not in snap['hashes']:snap['hashes'][name]=file_sha(p)
    legacy={name:dict(sha256=snap['hashes'][name],size=p.stat().st_size) for name,p in items0.items()}
    alias=hashlib.sha256(json.dumps(legacy,sort_keys=True).encode()).hexdigest()
    assert alias==ref['acquisition']['model_snapshot'],alias
    assert snap['hashes']['tokenizer.json']==ref['acquisition']['tokenizer_sha256']==file_sha(directory/'tokenizer.json')
    docs['historical_identity']=dict(method='natural_register_runner.snapshot',sha256=alias,files=legacy)
    t=Tokenizer.from_file(str(ROOT/'models/hf'/MODEL/'tokenizer.json'))
    for col,group in zip(cols,choice):
        assert all(t.decode([k]).strip().lower().replace('grey','gray')==col for k in group)
    allnames={x['noun']:x for x in items['rows']}
    pool=[x for x in items['rows'] if (x['review']=='primary')==(stage=='main')]
    assert len(pool)==(86 if stage=='main' else 26)
    if stage=='main':
        receipt=D.parent/'routine-work'/sys.argv[3]
        docs['pilot']=source(receipt,'conclusion.json')
        rp=read(receipt/'conclusion.json')
        assert rp['tech'] and rp['behavior'] and read(receipt/'questions.json')['design']['stage']=='pilot'
        assert file_sha(receipt/'test.py')==file_sha(HERE/'p4439_word.py')
        frames=[FRAMES[i] for i in rp['selected']]
    else:frames=FRAMES
    rows=[]
    def add(r,part,label,n):
        for lang in ['en','zh']:
            # With BPE, a closing parenthesis fuses with the following newline.
            en={'lime (fruit)':'lime fruit','nut (food)':'edible nut','nail (construction)':'construction nail',
                'volleyball (ball)':'volleyball','basketball (ball)':'basketball','mustard (food)':'mustard condiment'}
            word=en.get(r['noun'],r['noun']) if lang=='en' else r['zh']
            for j,(pre,end) in enumerate(frames):
                if part:end='\nPart: '+part+end
                text=pre+word+end
                x=t.encode(text,add_special_tokens=False)
                span=[i for i,(a,b) in enumerate(x.offsets) if a<len(pre)+len(word) and b>len(pre)]
                assert span and span[-1]<len(x.ids)-1 and t.decode(x.ids)==text
                assert t.decode([x.ids[i] for i in span])==word,(word,span)
                assert len(x.ids)<=56 and not any(c in (pre+end).lower() for c in cols)
                rows.append(dict(case_id=f'{stage}-{n}-{lang}-{j}',fid=r['id'],noun=r['noun'],text=text,
                    ids=x.ids,pos=[span[-1],len(x.ids)-1],span=span,purpose='part' if part else 'whole',query=part,
                    language=lang,frame=j,gold=cols.index(label),old_fail=r['prior_fail'],kind=r['kind'],
                    split='discovery' if stage=='pilot' or part else 'exposed_object_new_frames'))
    for i,r in enumerate(pool):add(r,'',r['label'],i)
    if stage=='main':
        for i,(word,part,label) in enumerate(PARTS):add(allnames[word],part,label,'part'+str(i))
    assert len(set(r['text'] for r in rows))==len(rows)
    power=check_phase(.23,86,.4,.025)
    assert power['pass']
    crit=('Exposed wording repair after v1 frequent non-colour first tokens. Unique full vocabulary top-1 in frozen expected group, both answers. Select two of six on excluded 26 only, by max minimum colour response count then min correct then first index. Require each frame and language >=65% colour first token, >=45% correct pilot or >=50% main. '
          'Vanilla split sham KL<=.02 agreement >=.97, exact duplicate sham. Same directional thresholds, primary two Chinese-name pooled-object paired comparisons: sham>cut and keep>randkeep by at least .23 net and p<=.025 each, EN same sign. No tuning. Vzero control now scales per-arm rotated delta to actual matched deletion dose for the same row/site; >=80% each with ratio .9-1.1 and norm>=.01. Auxiliary only. Part labels hypotheses. No new family or completed-generation claims.')
    cfg=dict(stage=stage,size=len(pool),scope='Exposed CoDa IDs. Translation is a proposed alias. English answer only. Not adjudicated fact edits.',
             criteria=crit,colors=cols,choices=choice,frames=len(frames),behavior_floor=.45 if stage=='pilot' else .50,
             heads=[[28,6],[28,8],[29,14],[29,10],[30,5],[32,9],[32,7],[32,11]],
             units=read(D.parent/'p4438/paired/conclusion.json')['units'],
             arms=['sham','cut','drop','keep','rand','randkeep','vzero','vrot','uzero','urot','repeat'],
             controls='Head +17 within layer. V0 fixed attention noun deletion. U0 all 51 at B34. Matched rotated residual controls. No changes to past positions.',
             power=power,docs=docs,physical_budget='<=45 min/run, <=4 GiB disk, one local CUDA model',
             expected_transfer='Old cut failure predicts more new failures conditional on new clean baseline; compare same colour and word length. Same fids forward paired retrieval. No training or threshold tuning.')
    write(tag,rows,cfg,snap,crit)
def write(tag,rows,cfg,snap,crit):
    path=D/(tag+'.questions.json')
    pp=D/(tag+'.plan.json')
    assert not pp.exists() and not path.exists()
    q=dict(design=cfg,cases=rows,snapshot=snap)
    save(path,q)
    code=file_sha(HERE/'p4439_word.py')
    identity=dict(questions_file_sha256=file_sha(path),entrypoint_sha256=code)
    plan=dict(schema='research_test_plan.v1',kind='real',domains=['KN'],family_ids=['unaided-colour-alias-word-v2'],
        title='P4439 '+tag+' 全词表首词问色与跨层等幅对照修复',
        objective='检验在不同词形下，物名直接读取及既定八个头的贡献。',
        principle='额外两个英语句框与中英文物名交叉，按物义合并。统一答前位置的原生计算，逐臂比较。',
        hypothesis='中文名也需要物名直读，保留八头优于同层错配头。',alternatives='同词复现、题型引导、首词偏置、间接传递或全局损伤。',
        criteria=crit,dataset=dict(id='unaided-colour-alias-word-v2',revision=tag,questions_file_sha256=file_sha(path),
            content_sha256=digest(q),case_count=len(rows),exposure=cfg['scope'],
            split_manifest_sha256=digest([[r['case_id'],r['split']] for r in rows])),
        acquisition=dict(model_id=MODEL,model_snapshot=snap['model_snapshot'],tokenizer_sha256=snap['tokenizer_sha256'],
            inputs_sha256=digest([r['ids'] for r in rows]),code_sha256=digest([code,file_sha(Path(__file__))]),
            environment_sha256=digest(runtime_identity()),precision='CUDA BF16 SDPA',seed=4439,
            generation=dict(script_args=[],sampling=False,new_tokens=0),
            capture=dict(layers=list(range(41)),readouts=['noun_last','last'],boundary='remote compact first-token scores and head/unit/dose captures; local embedding+40 post-block states; ordered bfloat16 bits as uint16; raw selected pre-O and MLP activations'),**identity),
        analysis=dict(method_version='p4439-word-v2',code_sha256=code,scoring_sha256=digest([crit,code]),
                      selection=cfg,required_artifact_roles=['case_results','native_field']),execution_args=[],**identity)
    print(tag,len(rows),max(len(x['ids']) for x in rows),cfg['power'],validate_plan(plan))
    save(pp,plan)
if __name__=='__main__':freeze(*sys.argv[1:3])
