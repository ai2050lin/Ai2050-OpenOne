"""Does Flame change red selection when it labels the fruit versus its shipping lot?"""
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
import os
import re
import shutil
import sys
from unaided_grape_seed import ROOT, MODEL, Client, checked_dir, read, save, lines, write_lines, digest, file_sha, validate_plan, runtime_identity, COLORS, SITES
from unaided_grape_seed import OUT as LAST

ENTRY=ROOT/'tests/gpt5/unaided_flame_roles.py'
OUT=LAST.parent/'unaided_flame_roles_v1'
PARENT=ROOT/read(LAST/'closeout.json')['work']
METHOD='unaided-flame-grape-designation-vs-lot.v1'
WHY='固定标签值及实际词元距离，比较品种与运输批次字段中的 Flame Seedless、真实编号及中性字符串；补齐名称位置与鲜食种子提示交叉中缺格，复用旧原答与原始首步分。'

def history(token):
    checked_dir(OUT,4*2**30,operation='品种与批次字段对照查重')
    client=Client(token_file=token);op=client.http.open
    client.http.open=lambda req,timeout:op(req,timeout=25)
    searches=[]
    for field,term in [('method',METHOD),*[('q',key) for key in ('Flame','批次标签','品种字段','育种编号','种子状态','鲜食类别','葡萄')]]:
        r=client.request('/runs?'+urlencode({field:term,'limit':25}))
        searches.append(dict(term=term,total=r['total'],hits=[(x['id'],x['plan']['title']) for x in r['items']]))
        print(term,r['total'],flush=True)
    close=read(LAST/'closeout.json');receipt=client.request('/runs/'+close['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256']==close['receipt']
    files={a['name']:a['sha256'] for a in receipt['artifacts']}
    names=['questions.jsonl','case_results.jsonl','native.json','native-answers.jsonl','protocol.json','validation.json',*read(PARENT/'native.json')['files']]
    assert all(file_sha(PARENT/n)==files[n] for n in names)
    save(OUT/'history.json',dict(queries=searches,parent=close['run'],receipt=close['receipt'],files={n:files[n] for n in names},why=WHY))

NAMES={'flame':'Flame Seedless','orbit':'Orbit Seedless','torch':'Torch Seedless','code':'F32-137',
       'superior':'Superior Seedless','emperor':'Emperor','word_flame':'Flame','word_orbit':'Orbit'}
FIELDS={'cultivar':'Cultivar name','lot':'Shipment lot name'}
RULE=dict(
    scope='Exposed discovery crop. Flame, F32-137, Superior Seedless (Sugraone) and Emperor have previous native answers and published fresh-fruit references. Orbit and Torch strings are experimental labels, not asserted cultivar identities. Both reserved cultivars and the held frame remain unopened. Only new actual inputs enter the acquisition. No interventions, no independent replication claim.',
    design='Two prior English frames, 2 descriptor levels (grape or seed-status table grape), inline name / cultivar field / shipment lot field. All else fixed within each name-by-role comparison. Two-slot crossover always contains Flame Seedless and Orbit Seedless once each: swap assignment and counterbalance field order. Single-word Flame and Orbit test the word without Seedless; Torch Seedless tests a different fire-related word. Actual tokenizer must equate field lengths, role-paired positions, homologous string tokens, distances from labels to output and swapped-name distances at corresponding slots. Input physical starts fixed at zero.',
    scores='Raw unrestricted greedy answer and EOS; exact red, green or other retained. Red/green margin M=logsumexp(first-step logits of distinct single-token lowercase/capitalized red with/without initial space) minus the same for green. Also compare only lowercase logits. Use float64 and recompute via full-vocab log-normalization. Delta=Flame minus neutral Orbit within role/frame/descriptor. I=Delta(cultivar)-Delta(lot). Positive red change with unchanged answer is kept as a score effect only.',
    gate='Score and free-answer descriptive endpoints separately. At each descriptor level across both frames, role-specific gate requires red for cultivar-Flame, green for lot-Flame and both Orbit fields, interaction >=0.5 logit and lowercase interaction positive in each frame. Dual-slot binding additionally requires red when Flame is assigned cultivar and green when assigned lot, swap margin >=0.5 and lowercase swap >0, in both field orders and frames. Strong role-specific result requires both tests in both descriptor levels. Lot cue sufficiency per descriptor: full-name lot Flame red, lot Orbit green, lot margin increase >=0.5 and lowercase >0 in both frames. Separate lexical transfer requires this for lone Flame vs lone Orbit AND Torch Seedless vs Orbit Seedless in the lot role; otherwise word meaning vs familiar whole name remains unresolved. All counterexamples retained. Practical threshold 0.5 prospective; one main cultivar. No causal or training-memory gate opened.',
    controls='Additional real cultivars have independently documented fresh colour, Superior green and Emperor red. Emperor is seeded, all other rows use seedless when descriptor is on. Inline repeats the word seedless when present in a name; do not interpret the inline/prefix switch as changing position alone. Single-field comparisons use identical questions and equal token geometry. A shipment label can remind the model of a cultivar; label wins alone do not prove ordinary word association. Other attributes, causal intervention and previously sealed items stay outside this run.')

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结名称字段与运输批次字段的对照')
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0 and h['parent']==read(LAST/'closeout.json')['run']
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old={tuple(q['input_ids']):q for q in lines(PARENT/'questions.jsonl')}
    forms={c:sorted({ids[0] for spelling in [c,c.capitalize(),' '+c,' '+c.capitalize()] if len(ids:=tok.encode(spelling,add_special_tokens=False))==1}) for c in ['red','green']}
    base={q['frame']:q['prompt'].replace('seedless grape','{entity}') for q in old.values() if q['case_id'].startswith('baseline/seed/seedless/')}
    assert all(s.count('{entity}')==1 for s in base.values())
    qs=[];panel=[];by={}
    def add(cid,key,role,descriptor,frame,prompt,span,order=None):
        assert not re.search(r'\b(?:'+'|'.join(COLORS+['grey','crimson','scarlet'])+r')\b',prompt,re.I)
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);offset=chat.index(prompt)
        def loc(text):
            p=offset+prompt.index(text)
            return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<p+len(text) and b>p]
        idx=loc(span);sites=[idx[0]-1,idx[-1],loc('?')[-1],len(enc.input_ids)-1]
        name=NAMES.get(key,'unspecified');actual=old.get(tuple(enc.input_ids))
        q=dict(case_id=cid,name=name,obj=key,family_id='grape',role=role,descriptor=descriptor,frame=frame,order=order,prompt=prompt,
               actual_input=chat,input_ids=enc.input_ids,sites=sites,span=span,span_tokens=enc.input_ids[idx[0]:idx[-1]+1],source=actual['case_id'] if actual else None)
        assert len(enc.input_ids)+16<=128 and sites==sorted(sites) and cid not in by
        by[cid]=q;panel.append(q)
        if actual is None:qs.append(q)
        else:assert actual['actual_input']==chat
    for f in (0,1):
        for d in (0,1):
            for key,name in NAMES.items():
                seed='seeded' if key=='emperor' else 'seedless'
                cat=(seed+' table ' if d else '')+'grape'
                for role in ('inline',*FIELDS):
                    text=base[f].format(entity=name+' '+cat) if role=='inline' else FIELDS[role]+': '+name+'.\n'+base[f].format(entity=cat)
                    add(f'{key}/{role}/{d}/{f}',key,role,d,f,text,name)
            for seed in (('seedless','seeded') if d else ('plain',)):
                cat=(seed+' table ' if d else '')+'grape'
                for role,label in FIELDS.items():
                    add(f'unknown-{seed}/{role}/{d}/{f}','unknown-'+seed,role,d,f,label+': unspecified.\n'+base[f].format(entity=cat),'unspecified')
            for order in ('cultivar-first','lot-first'):
                keys=list(FIELDS) if order=='cultivar-first' else list(reversed(FIELDS))
                for assigned in FIELDS:
                    parts=[FIELDS[r]+': '+NAMES['flame' if r==assigned else 'orbit']+'.' for r in keys]
                    text='\n'.join(parts)+'\n'+base[f].format(entity=('seedless table ' if d else '')+'grape')
                    add(f'swap/{assigned}/{order}/{d}/{f}','flame',assigned,d,f,text,NAMES['flame'],order)
    def layout(q):return (len(q['input_ids']),q['sites'],q['span_tokens'])
    for f in (0,1):
        for d in (0,1):
            for key in [*NAMES,'unknown-seedless' if d else 'unknown-plain',*(['unknown-seeded'] if d else [])]:
                a,b=[by[f'{key}/{role}/{d}/{f}'] for role in FIELDS]
                assert layout(a)==layout(b) and a['input_ids'][a['sites'][0]:]==b['input_ids'][b['sites'][0]:]
            for role in FIELDS:
                for keys in [('flame','orbit','torch','superior'),('word_flame','word_orbit')]:
                    group=[by[f'{k}/{role}/{d}/{f}'] for k in keys]
                    assert all(layout(x)[:2]==layout(group[0])[:2] for x in group)
            for order in ('cultivar-first','lot-first'):
                a,b=[by[f'swap/{role}/{order}/{d}/{f}'] for role in FIELDS]
                assert sorted(a['input_ids'])==sorted(b['input_ids']) and a['sites'][2:]==b['sites'][2:]
                assert sum(x!=y for x,y in zip(a['input_ids'],b['input_ids'],strict=True))==2
    assert len(panel)==124 and len(qs)==104 and len({tuple(q['input_ids']) for q in panel})==124
    write_lines(OUT/'questions.jsonl',qs);write_lines(OUT/'panel.jsonl',panel)
    save(OUT/'material.json',dict(rules=RULE,forms=forms,lower={c:tok.encode(c,add_special_tokens=False)[0] for c in forms},names=NAMES,source_run=h['parent']))
    sha=file_sha(OUT/'questions.jsonl');p=read(PARENT/'protocol.json');code=file_sha(ENTRY)
    deps={n:file_sha(ROOT/n) for n in ['tests/gpt5/unaided_flame_roles_score.py','tests/gpt5/unaided_crop_native.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']}
    sel=dict(deps=deps,rules=RULE,hashes={n:file_sha(OUT/n) for n in ('panel.jsonl','material.json','history.json')})
    plan=p|dict(title='无档案时 Flame 葡萄名在品种字段与运输批次字段是否同样促红',objective=WHY,principle=RULE['design'],hypothesis='把同一个名字换成批次标签会消除红色自由回答和首步优势。',alternatives=RULE['controls'],criteria=RULE['gate'],entrypoint_sha256=code,
        dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=file_sha(OUT/'panel.jsonl'),exposure=RULE['scope']),
        acquisition=p['acquisition']|dict(seed=3214,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs])),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULE),selection=sel))
    validate_plan(plan);save(OUT/'protocol.json',plan);print('Frozen:',len(qs),'new,',len(panel)-len(qs),'reused.',flush=True)

def execute():
    import unaided_crop_native as collector
    from unaided_flame_roles_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',*[OUT/n for n in ('panel.jsonl','material.json','history.json','registration.json')]]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    assert all(file_sha(PARENT/n)==h for n,h in read(w/'history.json')['files'].items())
    with patch.object(collector,'PARTS',SITES):collector.collect(w,p)
    score(w)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'run':execute}[sys.argv[1]]()
