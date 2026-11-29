"""Colour recall for one numbered physical product sold in two editions."""
import json
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
from unittest.mock import patch

from powder_name import powder, ROOT, MODEL, Client, checked_dir, read, save, lines, write_lines, digest, file_sha

OUT = ROOT / 'tests/gpt5/result/pool_set_colour_v1'
ENTRY = Path(__file__).resolve()
METHOD = 'unaided-aramith-tournament-edition.v1'
TITLE = '台球编号不变时，产品版本能否改变无提示的选色'
WHY = '复用无提示颜色的相同模型与四位置采集，新增同一实体系列的两款实际产品，比较编号单独、版本单独与两者共同出现对换色和保色的预测。'
TERMS = ['台球','撞球','pool balls','billiard','Aramith','实物编号','产品型号','Tournament TV Pro-Cup']

def work():
    return Path(read(OUT / 'work.json')['work'])

def history(token):
    checked_dir(OUT, 4 * 2**30, operation='正式中心查重台球产品版本')
    c = Client(token_file=token)
    hits = []
    for field, term in [('method', METHOD), *(('q', v) for v in TERMS)]:
        r = c.request('/runs?' + urlencode({field:term, 'limit':80}))
        hits.append(dict(term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
        print(term, r['total'], flush=True)
    prev = read(OUT.parent/'powder_full_name_v1/closeout.json')
    parent = ROOT / prev['work']
    receipt = c.request('/runs/'+prev['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and prev['receipt']==receipt['receipt_sha256'] and not receipt['missing_core_roles']
    snapshot = read(parent/'protocol.json')['acquisition']['model_snapshot']
    coverage = {}
    for term in TERMS:
        url = c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snapshot,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=45) as stream:
            r=json.load(stream)
        assert not r['items'] and r['visibility']=='authorized'
        coverage[term]=dict(total=r['total'],omissions=r['omissions'])
    save(OUT/'history.json', dict(queries=hits,case_counts=coverage,parent=prev,increment=WHY,coverage='Open catalog metadata only; no sealed case opened. Not a global novelty certificate.'))

SOURCES = {
    'wpa': 'https://wpapool.com/wp-content/uploads/2024/01/RECOMMENDED-EQUIPMENT-SPECIFICATIONS.pdf',
    'editions': 'https://aramith.com/aramith-tournament-worlds-reference/',
    'history': 'https://aramith.com/story-behind-aramith-tournament-black-colours/',
    'catalogue': 'https://aramith.com/regular-range-pool/',
}
EDITIONS = {'regular':'Aramith Tournament (regular edition)', 'tv':'Aramith Tournament TV Pro-Cup',
            'brand':'Aramith (edition unspecified)', 'generic':'unspecified'}
POSITIONS = ['产品栏末','球号栏末','问题末','回答前']
NUMBERS = [1,2,3,4,5,6,7,9,10,11,12,13,14,15]
REGULAR = ['yellow','blue','red','purple','orange','green','maroon']
TV = ['yellow','blue','red','pink','orange','green','light brown']
FRAMES = [
    'An American pool equipment inventory records the set and printed number above. For a solid ball inspect its main body; for a striped ball inspect its band. Ignore the number patch and all markings. What colour does this part have?',
    'A restorer is matching an American pool object ball to its original finish. Inspect the body on a solid or the band on a stripe, outside all printed markings. Which colour belongs on this surface?',
]
RULES = dict(split='One commercial product system, seven paired colour assignments. Solid and stripe are related replicate numbers. Frame 1 discovery, frame 2 held-out wording. Both predictions and scoring frozen before opening either. No population-level inference.',
    prediction='On both wordings and both linked numbers the regular and TV editions will switch correctly in groups 4 and 7, retain in the other five. Report every edition response and unchanged controls separately.',
    controls='Number only without brand and with brand but no edition; edition only without number. Same question and requested part definition for missing fields. A single answer per number can hit at most 12/14 edition-by-group endpoints; a single answer per edition can hit at most 2/14. Per frame average linked solid/stripe equally. Report empirical controls with unparsed/unknown separately. Bound their potential favourable completions by the fixed single-factor oracle, since the same control answer must be reused across its matched cells.',
    gate='Both wordings must pass all seven group pairs at both printed numbers, and improve on evaluable single-factor oracle bounds. An unspecified item has no unique truth; Unknown is not a colour. Candidate circuit remains gated by prior 24 independent object pairs and held-out prediction; this system counts as one.',
    scoring='Expected shade aliases fixed in pool_set_score.py. Accept listed labels, casing, final punctuation, separators and hyphen-normalization only. Plain brown is partial for light brown and also ambiguous for maroon; dark red or reddish brown marked near maroon, not a strict hit. Retain unparsed full raw responses and recognisable colour phrases separately. No retuning after opening.',
    limits='Catalogue reference describes intended production colours, not a measured individual. Edition text lengths can differ. No physical conclusion from residual differences.')

def freeze():
    from transformers import AutoTokenizer
    from unaided_crop_flesh import runtime_identity,validate_plan
    from pool_set_score import parse
    checked_dir(OUT,4*2**30,operation='冻结台球两版本配对')
    h=read(OUT/'history.json')
    if any(v['total'] for v in h['queries']) or any(v['total'] for v in h['case_counts'].values()):
        raise ValueError('Review matching centre metadata before acquiring new inputs')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    parent=ROOT/h['parent']['work']
    known={tuple(q['input_ids']) for q in lines(parent/'questions.jsonl')}
    samples=[]
    for frame,question in enumerate(FRAMES):
        for edition,label in EDITIONS.items():
            for num in NUMBERS+([None] if edition in ('regular','tv') else []):
                n=str(num) if num else 'unspecified'
                prefix='Set: '+label+'\nPrinted number: '+n+'\n'
                prompt=prefix+question+' Give only the colour name. If the item cannot be determined, answer Unknown.'
                assert not re.search(r'\b(red|pink|blue|green|brown|white|black|orange|purple|violet|maroon|yellow)\b',prompt,re.I)
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True); start=chat.index(prompt)
                def at(i):
                    return next(j for j,(a,b) in enumerate(enc.offset_mapping) if a<=i<b)
                sites=[at(start+len('Set: '+label)-1),at(start+len(prefix)-2),at(start+prompt.index('?')),len(enc.input_ids)-1]
                assert sites==sorted(sites) and len(enc.input_ids)+20<=128 and tuple(enc.input_ids) not in known
                group=(num-1)%8+1 if num else None
                ref=(REGULAR if edition=='regular' else TV)[group-1] if group and edition in ('regular','tv') else None
                assert not ref or parse(ref)[0]==ref
                samples.append(dict(case_id=f'{edition}/{n}/f{frame+1}',edition=edition,number=num,group=group,obj='poolset',count=n,
                    frame=frame,stage=('discovery','transfer')[frame],expected=[ref] if ref else [],prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites))
    assert len(samples)==len({tuple(q['input_ids']) for q in samples})==116
    write_lines(OUT/'questions.jsonl',samples)
    save(OUT/'material.json',dict(regular=REGULAR,tv=TV,sources=SOURCES,roles={'wpa':'§16, regular solids and stripes','editions':'Explicit 4/12 and 7/15 changes for these two products','history':'Traditional code, TV changes and exclusions specific to the third BLACK product','catalogue':'Distinct retail editions'},scope='Product specifications, one system',rules=RULES))
    p=read(parent/'protocol.json'); deps={name:file_sha(ROOT/name) for name in [
        'tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py','tests/gpt5/unaided_colour_run.py','tests/gpt5/unaided_crop_native.py',
        'tests/gpt5/unaided_crop_flesh.py','tests/gpt5/pool_set_score.py']}
    code=file_sha(ENTRY);sha=file_sha(OUT/'questions.jsonl')
    sel=dict(deps=deps,rules=RULES,hashes={n:file_sha(OUT/n) for n in ('material.json','history.json')})
    p=p|dict(title=TITLE,objective=WHY,principle=RULES['controls'],hypothesis=RULES['prediction'],alternatives=RULES['limits'],criteria=RULES['gate'],
        family_ids=['real-object-color','numbered-pool-balls'],entrypoint_sha256=code,
        dataset=p['dataset']|dict(id=METHOD,revision=sha,questions_file_sha256=sha,content_sha256=sha,case_count=len(samples),exposure=RULES['split'],split_manifest_sha256=digest([(q['case_id'],q['stage']) for q in samples])),
        acquisition=p['acquisition']|dict(seed=3221,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in samples]),capture=p['acquisition']['capture']|dict(readouts=POSITIONS)),
        analysis=p['analysis']|dict(method_version=METHOD,selection=sel,scoring_sha256=digest([RULES,deps['tests/gpt5/pool_set_score.py']]),code_sha256=digest(deps)))
    validate_plan(p); save(OUT/'protocol.json',p); print('116 unique frozen inputs; one product system, two fixed frames.',flush=True)

def execute():
    from pool_set_score import score
    import unaided_crop_native as native
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    record=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [record/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('history.json','material.json','registration.json')]:
        shutil.copyfile(src,w/src.name)
    plan=read(w/'protocol.json'); selection=plan['analysis']['selection']; qs=lines(w/'questions.jsonl')
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==plan['dataset']['content_sha256']
    assert digest(plan)==read(w/'preflight.json')['plan_sha256'] and read(record/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert all(file_sha(ROOT/n)==h for n,h in selection['deps'].items()) and all(file_sha(w/n)==h for n,h in selection['hashes'].items())
    assert digest([q['input_ids'] for q in qs])==plan['acquisition']['inputs_sha256']
    # No adaptive selection or parameter changes between the two sealed wordings.
    with patch.object(native,'PARTS',POSITIONS):
        native.collect(w,plan)
    score(w,plan)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
