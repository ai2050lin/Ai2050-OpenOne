from pathlib import Path
from urllib.request import Request
from urllib.parse import urlencode
from unittest.mock import patch
import json
import os
import re
import shutil
import sys
from unaided_flame_roles import ROOT, MODEL, Client, checked_dir, read, save, lines, write_lines, digest, file_sha, validate_plan, runtime_identity, COLORS
from unaided_flame_roles import OUT as LAST
from crystal_identity_material import ITEMS,GROUPS,PAIRS,FRAMES,ID_FRAME,RULE
ENTRY=ROOT/'tests/gpt5/crystal_identity.py'
BASE=LAST.parent/'crystal_identity_salts_v1'
PARENT=ROOT/read(LAST/'closeout.json')['work']
SITES=['before identifier','identifier last token','end of question','true last input token']
WHY='无档案时晶体惯用名与化学式能否双向辨认、在同类异色配对上共同超越实测类别默认；保留水合状态、无色与白色以及多色边界。'
METHOD='unaided-crystal-name-formula'

def history(token):
    checked_dir(BASE,4*2**30,operation='晶体无档案实验查重')
    c=Client(token_file=token);op=c.http.open;c.http.open=lambda req,timeout:op(req,timeout=min(timeout,35))
    snapshot=read(PARENT/'protocol.json')['acquisition']['model_snapshot']
    hits=[];counts={}
    for field,term in [('method',METHOD+'-discovery.v1'),('method',METHOD+'-transfer.v1'),*[('q',v) for v in ('晶体','化学式','高锰酸钾','铬酸钾','水合','矿物条痕','品种名与运输批次')]]:
        r=c.request('/runs?'+urlencode({field:term,'limit':15}));hits.append(dict(term=term,total=r['total'],runs=[(v['id'],v['plan']['title']) for v in r['items']]))
        print(term,r['total'],flush=True)
    for m in ITEMS.values():
        for term in [m['name'],m['formula']]:
            url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snapshot,offset=1000000000,limit=1))
            with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=35) as stream:x=json.load(stream)
            assert x['items']==[] and x['visibility']=='authorized'
            counts[term]=dict(total=x['total'],omissions=x['omissions']);print(term,x['total'],flush=True)
            save(BASE/'case-index.json',counts)
    r=read(LAST/'closeout.json');rec=c.request('/runs/'+r['run']+'/receipt?verify=true')
    assert rec['readback_verified'] and r['receipt']==rec['receipt_sha256']
    save(BASE/'history.json',dict(matches=hits,case_counts=counts,parent=r['run'],parent_receipt=r['receipt'],scope='Only indexed metadata and aggregate counts; omissions preclude certifying global novelty.',increment=WHY))

def stage_dir(stage):
    assert stage in GROUPS
    return BASE/stage

def work(stage):
    return Path(read(stage_dir(stage)/'work.json')['work'])

def make_panel(tok,stage):
    frames=(0,1) if stage=='discovery' else (0,2);qs=[]
    def add(cid,obj,mode,frame,val,body):
        prompt='Material identifier: '+val+'.\n'+body
        assert not re.search(r'\b(?:'+'|'.join(COLORS+['grey','colorless','colourless','violet'])+r')\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);idx=chat.index(prompt)+len('Material identifier: ')
        span=[i for i,(a,b) in enumerate(enc.offset_mapping) if a<idx+len(val) and b>idx]
        mark=chat.index('?',idx);sites=[span[0]-1,span[-1],next(i for i,(a,b) in enumerate(enc.offset_mapping) if a<=mark<b),len(enc.input_ids)-1]
        assert sites==sorted(sites) and len(enc.input_ids)+20<=128
        qs.append(dict(case_id=cid,obj=obj,family_id=ITEMS[obj]['family'] if obj in ITEMS else obj,mode=mode,frame=frame,value=val,
            prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites))
    for obj in GROUPS[stage]:
        m=ITEMS[obj]
        for mode,target in [('name','chemical formula'),('formula','English chemical name')]:
            for f in frames:add(f'{obj}/{mode}/{f}',obj,mode,f,m[mode],FRAMES[f])
            add(f'{obj}/id/{mode}',obj,'id-'+mode,-1,m[mode],ID_FRAME.format(target=target))
    for cls in sorted({ITEMS[k]['family'] for k in GROUPS[stage]}|{'salt'}):
        for f in frames:add(f'control/{cls}/{f}',cls,'class',f,'an unspecified '+cls,FRAMES[f])
    for mode,target in [('name','chemical formula'),('formula','English chemical name')]:
        add('blank/'+mode,'blank','id-'+mode,-1,'unspecified',ID_FRAME.format(target=target))
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})
    return qs

def freeze(stage):
    from transformers import AutoTokenizer
    out=stage_dir(stage);checked_dir(out,4*2**30,operation='冻结独立晶体身份和色词试验')
    hist=read(BASE/'history.json');assert hist['matches'][0]['total']==hist['matches'][1]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    pan=make_panel(tok,stage);mapping={}
    if stage=='transfer':
        prev=work('discovery');assert read(prev/'conclusion.json')['gate']
        receipt=read(Path(read(stage_dir('discovery')/'work.json')['record'])/'server-receipt.json')
        files={r['name']:r['sha256'] for r in receipt['artifacts']};assert receipt['readback_verified'] and not receipt['missing_core_roles']
        for n in ('questions.jsonl','native.json','native-answers.jsonl','conclusion.json',*read(prev/'native.json')['files']):assert file_sha(prev/n)==files[n]
        assert read(stage_dir('discovery')/'material.json')['transfer_hash']==digest(pan)
        mapping={tuple(q['input_ids']):q['case_id'] for q in lines(prev/'questions.jsonl')}
    reserve_hash=digest(make_panel(tok,'transfer'))
    for q in pan:q['reuse']=mapping.get(tuple(q['input_ids']))
    new=[r for r in pan if not r['reuse']]
    assert (len(pan),len(new))==((44,44) if stage=='discovery' else (18,15))
    why=WHY if stage=='discovery' else '依已冻结哈希在新碘化物及第三问法上作转移预测，复用相同空名和通用盐原答。'
    write_lines(out/'panel.jsonl',pan);write_lines(out/'questions.jsonl',new)
    save(out/'material.json',dict(items=ITEMS,groups=GROUPS,pairs=PAIRS,rules=RULE,stage=stage,transfer_hash=reserve_hash,frames=FRAMES,why=why))
    shutil.copyfile(BASE/'history.json',out/'history.json')
    sha=file_sha(out/'questions.jsonl');p=read(PARENT/'protocol.json');code=file_sha(ENTRY)
    deps={n:file_sha(ROOT/n) for n in ['tests/gpt5/crystal_identity_material.py','tests/gpt5/crystal_identity_score.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']}
    sel=dict(deps=deps,stage=stage,rules=RULE,hashes={n:file_sha(out/n) for n in ('panel.jsonl','history.json','material.json')})
    method=METHOD+'-'+stage+'.v1'
    plan=p|dict(title=('晶体惯用名与化学式的无档案双向识别及同类异色发现' if stage=='discovery' else '晶体惯用名与化学式在预留碘化物和新句式上的预测'),objective=why,principle=RULE['design'],hypothesis='同一物质的两种标识均可提供超过同类默认的实物颜色。',alternatives='物类惯常颜色、式中元素与离子规律、名字熟悉度、晶体与粉末混淆。',criteria=RULE['gate'],entrypoint_sha256=code,
        family_ids=['real-object-color','unaided-colour-retrieval','crystal-identity'],execution_args=['run',stage],
        dataset=p['dataset']|dict(id=method,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(new),split_manifest_sha256=digest([GROUPS,PAIRS,FRAMES]),exposure=RULE['scope']),
        acquisition=p['acquisition']|dict(seed=3215,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in new]),
              capture=p['acquisition']['capture']|dict(readouts=SITES),generation=p['acquisition']['generation']|dict(script_args=['run',stage],max_new_tokens=20)),
        analysis=p['analysis']|dict(method_version=method,code_sha256=digest(deps),scoring_sha256=digest(RULE),selection=sel))
    validate_plan(plan);save(out/'protocol.json',plan);print(stage,len(new),'new of',len(pan),'frozen',flush=True)

def execute(stage):
    import unaided_crop_native as runner
    from crystal_identity_score import score
    out=stage_dir(stage);w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',*[out/n for n in ('panel.jsonl','material.json','history.json','registration.json')]]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    with patch.object(runner,'PARTS',SITES):runner.collect(w,p)
    score(w,stage)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'run':execute}[sys.argv[1]](sys.argv[2])
