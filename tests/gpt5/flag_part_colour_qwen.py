"""Freeze a paired location test on two published flag drawings, preserve old lockbox wording."""
from collections import Counter
from pathlib import Path
import shutil,sys
from unittest.mock import patch
from transformers import AutoTokenizer
import flag_diagonal_parts as T
from flag_diagonal_reference import D as REF
from flag_corner_material import OUT, MAT, ROOT, rows, read, write_lines, save, file_sha, digest, validate_plan, checked_dir, runtime_identity

D=REF/'model';ENTRY=ROOT/'tests/gpt5/flag_part_colour_qwen.py'
METHOD='qwen14-two-chart-flag-name-part.v1'
NEW=[
    'A catalogue shows the national or territorial flag of {name} on a page, front facing the viewer with the pole on the left. What basic color touches the {location} corner?',
    'An atlas editor is describing the flag of {name}, shown from the front with the hoist on the left. At the {location} corner of the drawing, what basic hue reaches both edges?',
    'Consider the flag of {name} in a printed atlas. The front is visible, lying flat with its staff to the left. Give the basic hue at the {location} corner of the flag.',
    'Picture a flat front view of the flag of {name}, with the pole to your left. A reader points to the {location} corner. What basic color is present there?']
def versions():
    return T.F.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('flag_part_colour_qwen.py','flag_diagonal_parts.py','flag_diagonal_reference.py','flag_diagonal_mirror.py')}

def counts(pool):
    d=[r for r in pool if r['upper']!=r['lower']]
    return len(d),len({r['parent_group'] for r in d}),len({r[k] for r in d for k in ('upper','lower')}),len(pool)-len(d)
def ready(pool):
    return all(n>=t for n,t in zip(counts(pool),(12,6,3,6)))
def freeze():
    checked_dir(D,3*2**30,operation='两份实物图样的双角行为测试')
    ack=read(REF/'reference-closeout.json');assert not ack['missing']
    entries=rows(REF/'reference-cases.jsonl');old=read(REF/'plan.json')
    eligible=[r for r in entries if not r['missing']];disc=[r for r in eligible if r['stage']=='discovery'];hold=[r for r in eligible if r['stage']=='confirm']
    # Only move previously untouched whole families to discovery. Keep the future
    # confirmation groups unexposed to all earlier flag model measurements.
    moved=set()
    if not (ready(disc) and ready(hold)):
        from itertools import combinations
        groups=sorted({r['parent_group'] for r in hold})
        for n in range(1,len(groups)):
            feasible=[]
            for subset in combinations(groups,n):
                additional=[r for r in hold if r['parent_group'] in subset];left=[r for r in hold if r['parent_group'] not in subset]
                if ready(left) and ready(disc+additional):
                    feasible.append((len(additional),digest(list(subset)),subset))
            if feasible:moved=set(min(feasible)[-1]);break
        if not moved:raise ValueError('Both stages cannot meet independent material gate; no model execution')
    hist=read(REF/'historical-search.json');parent=read(OUT/'closeout-behavior.json')
    old_answers={r['case_id']:r for r in rows(ROOT/parent['work']/'case_results.jsonl')}
    src={r['iso']:r for r in eligible};table={r['code']:r for r in rows(REF/'both-corners.jsonl')}
    panel=[]
    for e in entries:
        g=e['iso'];a=table[g];panel.append(dict(a,missing=e['missing'],right=dict(colour=e['lower']),corner=e['upper'],stage='discovery' if e['parent_group'] in moved else e['stage']))
    write_lines(D/'both-corners.jsonl',panel);shutil.copyfile(REF/'historical-search.json',D/'historical-search.json')
    tok=AutoTokenizer.from_pretrained(T.F.B.MODEL,local_files_only=True);qs=[]
    for r in rows(OUT/'questions.jsonl'):
        if r['code'] not in src:continue
        o=src[r['code']];exposed='output' in old_answers[r['case_id']];st='discovery' if o['parent_group'] in moved else r['stage']
        for k in ('upper','lower'):
            hitid=r['case_id'];a,b=T.FRAGMENTS[r['frame_id']];assert a in r['prompt']
            if exposed:prompt=r['prompt'] if k=='upper' else r['prompt'].replace(a,b)
            else:
                suffix='\nReply with one lowercase English basic color word only, without punctuation.'
                prompt=NEW[r['frame']+2*int(st=='confirm')].format(name=r['noun'],location='upper left' if k=='upper' else 'lower right')+suffix
                assert prompt!=r['prompt']
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
            start=chat.index(r['noun'],chat.index(prompt));end=start+len(r['noun'])
            entity=[i for i,(x,y) in enumerate(enc.offset_mapping) if x<end and y>start];assert entity
            reuse=exposed and k=='upper';assert not reuse or (chat==r['actual_input'] and list(enc.input_ids)==r['input_ids'])
            qs.append(dict(r,case_id=f"{st}/{r['code']}/{r['frame']}/{k}",stage=st,cohort=st,which=k,parent_id=hitid if reuse else None,reuse=reuse,
                source='physical flag name and requested corner; no picture or colour options',part='upper left' if k=='upper' else 'lower right',color=o[k],expected=o[k],entity_tokens=entity,prompt=prompt,actual_input=chat,input_ids=list(enc.input_ids)))
    for q in qs:q.pop('controls',None)
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');v=versions();eh=file_sha(ENTRY)
    s=old['analysis']['selection']|dict(versions=v,panel=file_sha(D/'both-corners.jsonl'),reference_receipt=ack,source_files={k:file_sha(REF/k) for k in ('reference-cases.jsonl','source-amendment.json','reference-results.json')},history=file_sha(D/'historical-search.json'),
        width=max(old['analysis']['selection']['width'],16*((max(len(q['input_ids']) for q in qs)+T.F.S.CAP+15)//16)),moved_whole_families=sorted(moved),
        rules=T.RULE|dict(material='Both chart editions must agree at verified upper and lower corners under the parent material protocol. Inherit original splits if sufficient; otherwise transfer minimum number of entirely unmeasured geometric groups from original reserve into discovery, minimize number of objects then deterministic digest. Confirmation includes only unexposed objects and new wording. Preserve original gated unopened wording. Physical labels supplied externally only.'))
    p=old|dict(entrypoint_sha256=eh,title='两份图册共同确认的同一旗帜两角：只改变所问位置能否找回各自色词',
        dataset=old['dataset']|dict(id='two-published-flag-atlases-opposite-corners',content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest([(q['case_id'],q['family_id']) for q in qs]),exposure=s['rules']['material']),
        acquisition=old['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=eh,code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=old['acquisition']['generation']|dict(width=s['width'])),
        analysis=old['analysis']|dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(s['rules'])))
    validate_plan(p);save(D/'plan.json',p);print('Frozen',len(qs),'existing',sum(q['reuse'] for q in qs),'moved',sorted(moved),flush=True)
def collect():
    with patch.object(T,'D',D),patch.object(T,'versions',versions):T.collect()
if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
