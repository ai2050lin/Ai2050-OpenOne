"""Matched seed-status controls and new table-grape cultivar pairs on frozen frames."""
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
import os
import re
import shutil
import sys
from unaided_grape_names import ROOT,MODEL,Client,checked_dir,read,save,lines,write_lines,digest,file_sha,validate_plan,runtime_identity,COLORS,SITES
from unaided_grape_names import OUT as LAST

ENTRY=ROOT/'tests/gpt5/unaided_grape_seed.py'
OUT=LAST.parent/'unaided_grape_seed_v1'
PARENT=ROOT/read(LAST/'closeout.json')['work']
METHOD='unaided-grape-identity-vs-seed-class.v1'
WHY='在相同鲜果问句中实测无籽、有籽两个类别先验，用新鲜食品种的两个真实名称与种子条件及通用葡萄对照比较；逐格复用旧原答，品种与问法均预留。'

def history(token):
    print('Checking disk before archive search.',flush=True)
    checked_dir(OUT,4*2**30,operation='核对无籽与有籽葡萄对照历史')
    c=Client(token_file=token);headers=[]
    open_request=c.http.open
    c.http.open=lambda request,timeout:open_request(request,timeout=25)
    for k,term in [('method',METHOD),*[( 'q',s) for s in ('无籽','有籽','seedless grape','Ribier','Alphonse Lavallée','Sugraone','Perlette','Almeria','Ohanes','Flame Seedless','Autumn Royal','葡萄','鲜果表皮')]]:
        print('Query',term,flush=True)
        r=c.request('/runs?'+urlencode({k:term,'limit':10}))
        headers.append(dict(term=term,total=r['total'],runs=[[z['id'],z['plan']['title']] for z in r['items']]))
    print('Checking parent native file receipt.',flush=True)
    close=read(LAST/'closeout.json');rec=c.request('/runs/'+close['run']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==close['receipt'] and not rec['missing_core_roles']
    files={a['name']:a['sha256'] for a in rec['artifacts']}
    names=['questions.jsonl','case_results.jsonl','native-answers.jsonl','native.json','protocol.json','sources.json','view-check.json','validation.json',*read(PARENT/'native.json')['files']]
    assert all(file_sha(PARENT/n)==files[n] for n in names)
    save(OUT/'history.json',dict(queries=headers,parent=close['run'],receipt=close['receipt'],files={n:files[n] for n in names},increment=WHY,scope='Searchable metadata plus released discovery material.'))
    print([(r['term'],r['total']) for r in headers],flush=True)

from unaided_grape_seed_material import DISCOVERY,RESERVE,REFS,FRAME3,RULE

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结鲜食葡萄类别与品种对照')
    history=read(OUT/'history.json')
    assert history['queries'][0]['total']==0 and history['parent']==read(LAST/'closeout.json')['run']
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    prior=lines(PARENT/'questions.jsonl');by={q['case_id']:q for q in prior};prior_ids={tuple(q['input_ids']) for q in prior}
    templates=[by[f'generic/skin/{f}']['prompt'] for f in (0,1)]
    qs=[]
    def add(cid,cv,name,task,frame,prompt,span,target,accept):
        assert not re.search(r'\b(?:'+'|'.join(COLORS+['grey','amber','crimson','scarlet','noir','blanc','rouge'])+r')\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        def where(s):
            start=chat.index(prompt)+prompt.index(s);return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<start+len(s) and b>start]
        idx=where(span);sites=[idx[0]-1,idx[-1],where('?')[-1],len(enc.input_ids)-1]
        assert tuple(enc.input_ids) not in prior_ids and sites==sorted(sites) and len(enc.input_ids)+16<=128
        qs.append(dict(case_id=cid,obj=cv,family_id=cv,name=name,task=task,frame=frame,prompt=prompt,input_ids=enc.input_ids,actual_input=chat,sites=sites,target=target,accepted=accept,span=span))
    def skin(f,entity):
        assert templates[f].count('grape')==1
        return templates[f].replace('grape',entity)
    def explicit(f,seed,name):
        return 'Cultivar name: '+name+'.\n'+skin(f,seed+' table grape')
    for f in (0,1):
        for seed in ('seeded','seedless'):
            for mode in ('seed','class'):
                prompt=skin(f,seed+' grape') if mode=='seed' else explicit(f,seed,'unspecified')
                add(f'baseline/{mode}/{seed}/{f}','baseline',mode+' '+seed,'control',f,prompt,seed,None,[])
        add(f'baseline/table/{f}','baseline','table grape','control',f,skin(f,'table grape'),'table grape',None,[])
    for cv,meta in DISCOVERY.items():
        for i,name in enumerate(meta['names']):
            other=meta['names'][1-i];key=f'{cv}/{i}'
            for f in (0,1):
                for mode,prompt in [('bare',skin(f,name+' grape')),('class',explicit(f,meta['seed'],name))]:
                    add(f'{key}/{mode}/{f}',cv,name,mode,f,prompt,name,meta['target'],[meta['target']])
            add(key+'/crop',cv,name,'crop',0,by['syrah/crop']['prompt'].replace('Syrah',name),name,'grape',['grape','grapes','grapevine','grape vine'])
            prompt=f"A grape cultivar has the designation '{name}'. What other documented name, brand or identifier refers to this same cultivar? Give only one alternative designation, or unknown."
            add(key+'/alias',cv,name,'alias',0,prompt,name,other,[other,*meta['other_names']])
    for key,name in [('thompson','Thompson Seedless'),('sultanina','Sultanina')]:
        for f in (0,1):
            assert by[f'{key}/skin/{f}']['prompt']==skin(f,name+' grape')
            add(f'anchor/{key}/class/{f}','anchor',name,'class',f,explicit(f,'seedless',name),name,'green',['green'])
    assert len(qs)==74 and len({tuple(q['input_ids']) for q in qs})==74
    save(OUT/'material.json',dict(discovery=DISCOVERY,reserve=RESERVE,held_frame=FRAME3,sources=REFS,freeze=RULE))
    write_lines(OUT/'questions.jsonl',qs);p=read(PARENT/'protocol.json');sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    deps={n:file_sha(ROOT/n) for n in ('tests/gpt5/unaided_grape_seed_score.py','tests/gpt5/unaided_grape_seed_material.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py')}
    plan=p|dict(title='真实葡萄品种能否超过无籽、有籽与鲜食类别的默认选色',objective=WHY,principle=RULE['input'],hypothesis='两个真实名称都能提供比同种子状态鲜食葡萄更准确的外皮色。',alternatives=RULE['endpoints'],criteria=RULE['gate'],entrypoint_sha256=code,
        dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=digest([DISCOVERY,RESERVE,FRAME3]),exposure=RULE['scope']),
        acquisition=p['acquisition']|dict(seed=3213,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs])),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULE),selection=dict(deps=deps,material=file_sha(OUT/'material.json'),history=file_sha(OUT/'history.json'),rules=RULE)))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('Frozen',len(qs),'new inputs;',len(RESERVE),'reserved cultivars; 1 reserved frame.',flush=True)

def execute():
    import unaided_crop_native as collector
    from unaided_grape_seed_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'registration.json',OUT/'history.json',OUT/'material.json']:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    for n,h in sel['deps'].items():assert file_sha(ROOT/n)==h
    for key in ('material','history'):assert file_sha(w/(key+'.json'))==sel[key]
    for n,h in read(w/'history.json')['files'].items():assert file_sha(PARENT/n)==h
    with patch.object(collector,'PARTS',SITES):collector.collect(w,p)
    score(w)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'run':execute}[sys.argv[1]]()
