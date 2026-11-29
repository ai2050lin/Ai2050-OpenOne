"""A fixed cation by anion-family rectangle with two archived and two new identities."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request
from unittest.mock import patch
import json
import os
import shutil
import sys

import crystal_identity as parent
from crystal_identity import ROOT,MODEL,Client,checked_dir,read,save,lines,write_lines,digest,file_sha,SITES
from crystal_identity_material import FRAMES,item

ENTRY=Path(__file__).resolve()
OUT=parent.BASE.parent/'crystal_component_cross_v1'
OLD=parent.work('discovery')
ACK=parent.stage_dir('discovery')/'closeout.json'
METHOD='unaided-crystal-component-cross.v1'
WHY='在铜镁×氧化物或水合硫酸盐的四个实物身份中，比较完整标识与单一成分提示的自由作答，复用既有硫酸盐和原始反例。'
NEW={
    'cuo':item('copper(II) oxide','CuO','metal oxide',['black','gray','steel-gray','steel gray','iron-gray','iron gray'],['cupric oxide','copper monoxide','tenorite'],'普通外观黑或钢灰；不含透射薄片或显微反射色。','https://rruff.geo.arizona.edu/doclib/hom/tenorite.pdf','https://publications.gc.ca/collections/collection_2025/pch/NM95-59-11-2004-eng.pdf'),
    'mgo':item('magnesium oxide','MgO','metal oxide',['colorless'],['magnesia','periclase'],'纯单晶无色，粉末白色，含杂质另计。','https://crystal-gmbh.com/shared/downloads/datenblaetter/substrates_de/MgO_Magnesium_Oxide.pdf','https://eprints.soton.ac.uk/393624/1/77084477.pdf')}
MATERIAL={k:parent.ITEMS[k] for k in parent.GROUPS['discovery']}|NEW
CELLS={'copper':('Cu','sulfate'),'magnesium':('Mg','sulfate'),'cuo':('Cu','oxide'),'mgo':('Mg','oxide')}
ION={'Cu':'a crystalline compound containing copper(II), other components unspecified','Mg':'a crystalline compound containing magnesium(II), other components unspecified','sulfate':'a crystalline compound containing sulfate, other components unspecified','oxide':'a crystalline compound containing oxide, other components unspecified'}
RULE=dict(question=WHY,split='Exposed/exploratory rectangle. Two former sulfate identities and all 44 original cases reused exactly. Oxide identities new to this acquisition. Both prompt frames familiar. Reserved iodides and third frame inaccessible. The shared four salts are one rectangle, not four independent studies.',
    gate='Per wording all four identities under both name and formula hit accepted terminating answers (8/8), all four transfer name to formula and formula to name, both blanks unknown. The eight scored complete identifiers must strictly beat both observed single-component baselines separately; ambiguous or non-color generic outputs make comparative gate unassessable, not free errors. Also beat the best fixed component-only oracle scored on the four sets, with all ties disclosed. Both frames needed. Registered 24 independent pairs required for mechanism or population confirmation.',
    oxide_gate='The overall grid already includes prior magnesium misses. Separately, prospectively predict both new oxide identities recognized in both directions, and acceptable EOS answers for both identifiers in both frames, exceeding the observed oxide-only comparator in each frame if scorable. This tests a new pair, not a new independent rectangle. On the matched Cu pair predict blue sulfate vs black/gray oxide in all four name/frame comparisons; on the Mg pair predict same colorless across both.',
    score='Use Phase 3215 complete-answer normalization and explicit oxide hue lists. No extra hue adjectives admitted post hoc. Declared Mg alternate powder word white and answers including white retained as reference mismatches. Screen only descriptions without ID for exploratory audit of prior miss variants. Each hit/EOS, missing or ambiguous control and both token-level regions retained. No independent human rater. Never change historic scores.',
    baseline='Equal weight per distinct observed identity within each of the four component classes. For leave-one-compound-out prediction each remaining same-component cell casts one vote shared equally among its accepted basic hue categories, treating gray word variants as gray and oxide black or gray as an unweighted reported range. Score tie mass inside target set. Joint oracle is a descriptive best-possible single-component lookup on all four reference sets, never an out-of-sample predictor or a mineral population frequency.',
    alternatives='Water content changes with anion family; complete identity may evoke form, word familiarity or composition rather than entity-specific stored weights. CuO natural macroscopic reference and sourced synthetic MgO single-crystal descriptions have different provenance. Qwen gets text only; single-ion prompts underdetermine compounds. No token-level interventions.')

def history(token):
    checked_dir(OUT,4*2**30,operation='单晶物名与单成分对照查重')
    c=Client(token_file=token);hits=[];counts={}
    for fld,term in [('method',METHOD),*[( 'q',s) for s in ['晶体惯用名','单成分','氧化镁','氧化铜','矿物表面与粉末','Tutton']]]:
        v=c.request('/runs?'+urlencode({fld:term,'limit':15}))
        hits.append(dict(term=term,total=v['total'],ids=[r['id'] for r in v['items']]))
    snap=read(OLD/'protocol.json')['acquisition']['model_snapshot']
    for term in ('copper(II) oxide','magnesium oxide','CuO','MgO','tenorite','periclase'):
        url=c.base+'/api/research/workspace/private/evidence?'+urlencode(dict(q=term,source='case',snapshot=snap,limit=1,offset=1000000000))
        with c.http.open(Request(url,headers={**c.auth,'Accept':'application/json'}),timeout=35) as stream:v=json.load(stream)
        assert not v['items'] and v['visibility']=='authorized'
        counts[term]=dict(total=v['total'],omissions=v['omissions'])
    ack=read(ACK);rec=c.request('/runs/'+ack['run']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==ack['receipt'] and not rec['missing_core_roles']
    hh={a['name']:a['sha256'] for a in rec['artifacts']}
    for n in ['questions.jsonl','panel.jsonl','native.json','case_results.jsonl','native-answers.jsonl','物品原值-3D.html',*read(OLD/'native.json')['files']]:assert file_sha(OLD/n)==hh[n]
    save(OUT/'history.json',dict(queries=hits,case_counts=counts,parent=ack['run'],receipt=ack['receipt'],hashes=hh,why=WHY))
    print('Registered metadata and indexed case counts only:',[(r['term'],r['total']) for r in hits],counts,flush=True)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结单成分对照');tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old=lines(OLD/'questions.jsonl');qs=[q|{'reuse':q['case_id']} for q in old];oldseq={tuple(q['input_ids']) for q in qs}
    with patch.object(parent,'ITEMS',NEW),patch.object(parent,'GROUPS',{'discovery':list(NEW)}):
        extra=parent.make_panel(tok,'discovery')
    for q in extra:
        if tuple(q['input_ids']) not in oldseq:qs.append(q|{'reuse':None})
    for ion,value in ION.items():
        for f,frame in enumerate(FRAMES[:2]):
            proto=next(q for q in extra if q['case_id']==f'control/metal oxide/{f}')
            prompt=proto['prompt'].replace(proto['value'],value);chat=proto['actual_input'].replace(proto['prompt'],prompt)
            enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(value)
            span=[i for i,(a,b) in enumerate(enc.offset_mapping) if a<start+len(value) and b>start]
            mark=chat.index('?',start);sites=[span[0]-1,span[-1],next(i for i,(a,b) in enumerate(enc.offset_mapping) if a<=mark<b),len(enc.input_ids)-1]
            assert sites==sorted(sites) and len(enc.input_ids)+20<=128
            qs.append(proto|dict(case_id=f'ion/{ion}/{f}',obj='ion-'+ion,family_id='component-'+ion,value=value,prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites,reuse=None))
    fresh=[q for q in qs if not q['reuse']]
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})==66 and len(fresh)==22
    write_lines(OUT/'panel.jsonl',qs);write_lines(OUT/'questions.jsonl',fresh)
    save(OUT/'material.json',dict(items=MATERIAL,grid=CELLS,ions=ION,rules=RULE))
    p=read(OLD/'protocol.json');sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);deps=dict(p['analysis']['selection']['deps'])
    for f in (parent.ENTRY,ENTRY.with_name('crystal_component_score.py')):deps[f.relative_to(ROOT).as_posix()]=file_sha(f)
    sel=dict(deps=deps,rules=RULE,hashes={n:file_sha(OUT/n) for n in ('panel.jsonl','material.json','history.json')})
    p=p|dict(title='只给一种成分，能否解释铜镁四种晶体的完整选色',objective=WHY,principle=RULE['baseline'],criteria=RULE['gate'],hypothesis='完整标识能在两种问法下同时超过只给阳离子或阴离子的答案与单成分查表上限。',alternatives=RULE['alternatives'],entrypoint_sha256=code,execution_args=['run'],
        dataset=p['dataset']|dict(id=METHOD,revision=sha,case_count=len(fresh),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(CELLS),exposure=RULE['split']),
        acquisition=p['acquisition']|dict(seed=3216,code_sha256=digest(deps),environment_sha256=digest(parent.runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in fresh]),generation=p['acquisition']['generation']|dict(script_args=['run'])),
        analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULE),selection=sel))
    parent.validate_plan(p);save(OUT/'protocol.json',p);print('Frozen',len(fresh),'new and',len(old),'reuse.',flush=True)

def execute():
    import unaided_crop_native as runner
    from crystal_component_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',*[OUT/n for n in ('panel.jsonl','material.json','history.json','registration.json')]]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');sel=p['analysis']['selection']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    with patch.object(runner,'PARTS',SITES):runner.collect(w,p)
    score(w)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
