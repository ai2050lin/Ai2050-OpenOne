from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from urllib.request import Request
import json
import os
import re
import shutil
import sys
import time
from crystal_component_cross import ROOT,MODEL,Client,checked_dir,read,save,lines,write_lines,digest,file_sha,parent
from solid_form_material import SOURCE,GROUPS,FORMS,QUESTIONS,RULE,SITES
from crystal_identity_material import ID_FRAME

OUT=parent.BASE.parent/'solid_form_colour_v1'
ENTRY=Path(__file__).resolve()
METHOD='unaided-solid-form-colour-transfer.v1'
WHY='单独替换单晶、细粉观察形态，预测真实颜色条件切换及保色；复用旧单晶原答作桥接，在新有机晶体与新句式上检验预先冻结的预测。'
TITLE='同一物质的单晶与粉末：两类实物的无档案选色'
OLD=parent.work('discovery')
CROSS=Path(read(OUT.parent/'crystal_component_cross_v1/work.json')['work'])
PARENTS=(OLD,CROSS)
FRAMES={'main':(0,1),'transfer':(0,2)}
def work():return Path(read(OUT/'work.json')['work'])

def history(token):
    checked_dir(OUT,4*2**30,operation='查重固体形态变换及原场')
    c=Client(token_file=token);hits=[];counts={};receipts={}
    for field,term in [('method',METHOD),*[('q',v) for v in ('单晶','粉末','条痕','硝酸钾','核黄素','柠檬酸','未提示物体颜色','晶体身份')]]:
        r=c.request('/runs?'+urlencode({field:term,'limit':28}));hits.append(dict(term=term,total=r['total'],runs=[(x['id'],x['plan']['title']) for x in r['items']]))
    snapshot=read(CROSS/'protocol.json')['acquisition']['model_snapshot']
    for v in ('KNO3','potassium nitrate','anhydrous citric acid','riboflavin'):
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=v,source='case',snapshot=snapshot,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=35) as stream:r=json.load(stream)
        assert not r['items'] and r['visibility']=='authorized'
        counts[v]=dict(total=r['total'],omissions=r['omissions'])
    for d in PARENTS:
        ack=read(d/'closeout.json');r=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['receipt_sha256']==ack['receipt'] and r['readback_verified'] and not r['missing_core_roles']
        hh={a['name']:a['sha256'] for a in r['artifacts']}
        need=['questions.jsonl','case_results.jsonl','native.json','native-answers.jsonl','物品原值-3D.html',*read(d/'native.json')['files']]
        assert all(file_sha(d/n)==hh[n] for n in need)
        receipts[ack['run']]=dict(receipt=ack['receipt'],hashes={n:hh[n] for n in need},work=d.relative_to(ROOT).as_posix())
    save(OUT/'history.json',dict(queries=hits,case_counts=counts,parents=receipts,why=WHY))
    print('History:',[(q['term'],q['total']) for q in hits],counts,flush=True)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结形态成对材料')
    assert read(OUT/'history.json')['queries'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);out={};pairs={}
    old={tuple(q['input_ids']):(d,q) for d in PARENTS for q in lines(d/'questions.jsonl')}
    def add(k,m,f,form,stage,value):
        cid=f'{k}/{m}/{f}/{form}'
        if cid in out:return
        state=FORMS[form];base='Material identifier: '+value+'.\nObserved form: '+state+'.\n'
        body=QUESTIONS[f] if m!='identity' else ID_FRAME.format(target='chemical formula' if f==0 else 'English chemical name')
        prompt=base+body
        assert not re.search(r'\b(?:white|black|blue|gray|grey|yellow|red|green|orange|purple|colourless|colorless|transparent)\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        e=tok(chat,add_special_tokens=False,return_offsets_mapping=True);a=chat.index(prompt)+len('Material identifier: ')
        b=chat.index('Observed form: ',a)+len('Observed form: ');mark=chat.index('?',b)
        def at(x):return next(i for i,(l,r) in enumerate(e.offset_mapping) if l<=x<r)
        sites=[at(a+len(value)-1),at(b+len(state)-1),at(mark),len(e.input_ids)-1]
        assert sites==sorted(sites) and len(e.input_ids)+20<=128 and tuple(e.input_ids) not in old
        out[cid]=dict(case_id=cid,obj=k,mode=m,frame=f,form=form,stage=stage,value=value,family_id=k,prompt=prompt,actual_input=chat,input_ids=e.input_ids,sites=sites,slot=[at(b),sites[1]],reuse=None)
    for stage,ks in GROUPS.items():
        for f in FRAMES[stage]:
            for k in (*ks,'anonymous'):
                for m in (('anon',) if k=='anonymous' else ('name','formula') if stage=='main' else ('name',)):
                    v='unspecified' if k=='anonymous' else SOURCE[k][1 if m=='name' else 2]
                    for form in FORMS:add(k,m,f,form,stage,v)
                    a,b=[out[f'{k}/{m}/{f}/{form}'] for form in ('crystal','powder')]
                    lo,hi=a['slot'];assert a['slot']==b['slot'] and a['sites']==b['sites'] and hi-lo==2
                    assert a['input_ids'][:lo]==b['input_ids'][:lo] and a['input_ids'][hi+1:]==b['input_ids'][hi+1:]
                    if k!='anonymous':pairs[f'{k}/{m}/{f}']=[a['case_id'],b['case_id']]
        if stage=='main':
            for f in (0,1):add('nitrate','identity',f,'neutral',stage,SOURCE['nitrate'][1+f])
    qs=list(out.values());assert len(qs)==len({tuple(q['input_ids']) for q in qs})==71 and len(pairs)==20
    write_lines(OUT/'questions.jsonl',qs)
    save(OUT/'material.json',dict(sources=SOURCE,groups=GROUPS,frames=FRAMES,slots=FORMS,pairs=pairs,rules=RULE,acquisition_order=list(GROUPS)))
    bridge=[]
    for d in PARENTS:
        rec=read(d/'closeout.json');results={r['case_id']:r for r in lines(d/'case_results.jsonl')}
        for q in lines(d/'questions.jsonl'):
            if q['obj'] in ('cuo','mgo','magnesium') and q['mode'] in ('name','formula'):
                v=results[q['case_id']];bridge.append(dict(run=rec['run'],work=rec['work'],case_id=q['case_id'],prompt=q['prompt'],output=v['output'],eos=v['eos'],file=v['file'],row=v['row'],obj=q['obj']))
    assert len(bridge)==12;write_lines(OUT/'old-bridge.jsonl',bridge)
    p=read(CROSS/'protocol.json');sha=file_sha(OUT/'questions.jsonl');dct=dict(p['analysis']['selection']['deps'])
    for fl in (ENTRY.with_name('solid_form_score.py'),ENTRY.with_name('solid_form_material.py'),ENTRY.with_name('crystal_component_cross.py')):
        dct[fl.relative_to(ROOT).as_posix()]=file_sha(fl)
    sel=dict(deps=dct,hashes={n:file_sha(OUT/n) for n in ('history.json','material.json','old-bridge.jsonl')},rules=RULE)
    p=p|dict(title=TITLE,objective=WHY,principle=RULE['design'],hypothesis='不提供答案时仍能按观察形态切换三个无机物及柠檬酸的颜色，并保持氧化铜、核黄素的允许色。',alternatives=RULE['limits'],criteria=RULE['gate'],execution_args=['run'],entrypoint_sha256=file_sha(ENTRY),
        dataset=p['dataset']|dict(id=METHOD,case_count=len(qs),revision=sha,content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([GROUPS,FRAMES,pairs]),exposure=RULE['split']),
        acquisition=p['acquisition']|dict(seed=3217,code_sha256=digest(dct),environment_sha256=digest(parent.runtime_identity()),entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),capture=p['acquisition']['capture']|dict(readouts=SITES),generation=p['acquisition']['generation']|dict(script_args=['run'])),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(dct),scoring_sha256=digest(RULE),selection=sel))
    parent.validate_plan(p);save(OUT/'protocol.json',p);print('Frozen input counts',[(g,sum(q['stage']==g for q in qs)) for g in GROUPS],flush=True)

def execute():
    import unaided_crop_native as native
    from solid_form_score import score_stage,finish
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',*[OUT/n for n in ('material.json','history.json','old-bridge.jsonl','registration.json')]]:
        shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection'];qs=lines(w/'questions.jsonl')
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(w/'preflight.json')['plan_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id'] and all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    answers=[];allfiles={};starts=[];eos=None
    for stage in GROUPS:
        d=w/stage;d.mkdir(exist_ok=True);part=[q for q in qs if q['stage']==stage];write_lines(d/'questions.jsonl',part)
        if stage=='transfer':assert read(w/'main-scored.json')['observed_completed_pairs']>0
        print('Starting frozen cohort',stage,len(part),flush=True);starts.append(time.time())
        with patch.object(native,'PARTS',SITES):native.collect(d,p)
        nr=read(d/'native.json')
        assert nr['positions']==SITES and (eos is None or eos==nr['eos']);eos=nr['eos']
        score_stage(w,d,stage)
        for fn,h in nr['files'].items():
            assert file_sha(d/fn)==h
            dest=stage+'-'+fn;assert not (w/dest).exists();(d/fn).rename(w/dest);allfiles[dest]=h
        answers.extend(lines(d/'native-answers.jsonl'))
    write_lines(w/'native-answers.jsonl',answers);save(w/'native.json',dict(files=allfiles,eos=eos,positions=SITES,width=128,start=0,weights=p['acquisition']['model_snapshot'],started=starts))
    finish(w)
if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
