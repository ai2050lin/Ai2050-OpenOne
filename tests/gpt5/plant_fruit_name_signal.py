"""Capture the last token of each plant name and validate earlier colour predictions."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

import plant_fruit_name_material as material
import plant_fruit_name_predict as scoring
import plant_organ_crossed_b32 as parent
import plant_organ_b32_reference_margin as diagnosis
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,assert_closed,checked_dir,digest,
    file_sha,read,readback,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=material.HERE
OUT=material.OUT
SCRIPT=HERE/'plant_fruit_name_signal.py'
BUDGET=720
DEPENDENCIES=[SCRIPT,Path(scoring.__file__),Path(material.__file__),HERE/'plant_fruit_name_replay.html',
    parent.SCRIPT,parent.layers.SCRIPT,parent.layers.local.SCRIPT,Path(parent.generation.__file__),
    HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py']


def name_sites(row,tok):
    text=row['actual_input']
    marker='\nPlant: '
    if text.count(marker)!=1:
        raise ValueError('Cannot identify the unique plant name field')
    start=text.index(marker)+len(marker)
    end=start+len(row['display'])
    if text[start:end]!=row['display'] or not text[end:].startswith('.\nOrgan: fruit.'):
        raise ValueError('Incorrect plant name or organ boundary')
    encoded=tok.encode(text,add_special_tokens=False)
    if encoded.ids!=row['input_ids']:
        raise ValueError('Archived tokenizer alignment differs')
    hits=[i for i,(a,b) in enumerate(encoded.offsets) if a<end and b>start]
    if not hits or hits!=list(range(hits[0],hits[-1]+1)):
        raise ValueError('Name span is empty or discontinuous')
    a,b=encoded.offsets[hits[0]][0],encoded.offsets[hits[-1]][1]
    if a>start or text[a:start].strip() or b!=end or hits[0]<1:
        raise ValueError('Name token leaks into punctuation or another field')
    row.update(span=hits,sites=[hits[0]-1,hits[-1],len(encoded.ids)-1],name_end_token=tok.decode([encoded.ids[hits[-1]]]))
    return row


def prepare(client):
    mat=read(OUT/'material.json')
    if len(mat['held'])<mat['minimum'] or len(mat['held'])>mat['cap']:
        raise ValueError('Insufficient independent test genera')
    origin,work=diagnosis.active_source()
    originals=[q for q in lines(work/'questions.jsonl') if q['part']=='fruit' and q['cohort']=='new']
    old=read(work/'protocol.json')
    acq=old['acquisition']
    if snapshot(MDL)!=acq['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=acq['tokenizer_sha256']:
        raise ValueError('Wrong model or tokenizer snapshot')
    token=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    plants={r['genus']:r for r in mat['fit']}
    rows=[name_sites(dict(q,cohort='fit',botanical_family=plants[q['family_id']]['family']),token) for q in originals]
    template={(q['mode'],q['frame']):q for q in originals}
    if set(plants)&{r['genus'] for r in mat['held']} or len(rows)!=192:
        raise ValueError('Failed genus separation or incomplete parent')
    for plant in mat['held']:
        for mode in ('common','latin'):
            for frame in (0,1):
                base=template[mode,frame]
                name=plant['alias' if mode=='common' else 'taxon']
                key='\nPlant: '+base['display']+'.\n'
                replacement='\nPlant: '+name+'.\n'
                if base['actual_input'].count(key)!=1:
                    raise ValueError('Unrecognized original plant field')
                chat=base['actual_input'].replace(key,replacement)
                row=dict(case_id=f"{plant['genus']}/{mode}/{frame}/fruit",family_id=plant['genus'],cohort='held',botanical_family=plant['family'],
                    mode=mode,frame=frame,part='fruit',display=name,alias=plant['alias'],noun=plant['taxon'],source=plant['url'],gbif=plant['gbif'],
                    answers=plant['colors']['fruit'],prompt=base['prompt'].replace(key,replacement),actual_input=chat,input_ids=token.encode(chat,add_special_tokens=False).ids)
                rows.append(name_sites(row,token))
    if len(rows)%8 or len({q['case_id'] for q in rows})!=len(rows) or max(len(q['input_ids']) for q in rows)+12>208:
        raise ValueError('Runner geometry insufficient')
    write_questions(OUT/'questions.jsonl',rows)
    diagnostic=read(diagnosis.OUT/'readback.json')
    receipt=client.request('/runs/'+diagnostic['run_id']+'/receipt?verify=true')
    hashes={a['name']:a['sha256'] for a in receipt['artifacts']}
    if receipt['receipt_sha256']!=diagnostic['receipt_sha256'] or not receipt['readback_verified'] or file_sha(diagnosis.OUT/'conclusion.json')!=hashes['conclusion.json']:
        raise ValueError('Wrong archive for B32 recovery comparison')
    save(OUT/'b32-calibration.json',read(diagnosis.OUT/'conclusion.json')['fits']['fruit'])
    qsha=file_sha(OUT/'questions.jsonl')
    deps={p.name:file_sha(p) for p in DEPENDENCIES}
    policy=dict(rules=scoring.RULES,blocks=scoring.BLOCKS,choices=old['analysis']['selection']['choices'],budget=BUDGET,
        dependencies=deps,parent=mat['parent_sha'],b32_calibration_source=receipt['receipt_sha256'],
        artifacts={n:file_sha(OUT/n) for n in ('centre-search.json','material.json','b32-calibration.json')})
    plan=old|dict(title='果色提问前物名末位的跨属预测与同答红色对照',objective=scoring.RULES['question'],hypothesis='The raw state at the last name token improves on a matched lexical, taxonomic and organ-prior baseline in unseen genera.',
        alternatives='Prior fruit associations, spelling and botanical family, final output priors, reference coverage and position.',criteria=scoring.RULES['gate']+' '+scoring.RULES['controls'],
        principle=scoring.RULES['prediction'],dataset=old['dataset']|dict(id='fruit-before-organ-name-terminal-native',case_count=len(rows),content_sha256=qsha,
            questions_file_sha256=qsha,split_manifest_sha256=digest([(q['case_id'],q['cohort']) for q in rows]),exposure=mat['material_rule']),
        acquisition=acq|dict(questions_file_sha256=qsha,inputs_sha256=digest([q['input_ids'] for q in rows]),entrypoint_sha256=file_sha(SCRIPT),code_sha256=digest(deps),
            environment_sha256=digest(parent.layers.runtime_identity()),generation=dict(script_args=['worker'],greedy_steps=12,old_completions='reused; current first token verified',width=208,batch=8),
            capture=dict(layers=list(range(41)),readouts=['before_name','last_name_token','answer'],boundary='Embedding and outputs of all native blocks at registered actual token offsets; unrestricted next token and grouped logits.')),
        analysis=dict(method_version=material.METHOD,selection=policy,code_sha256=digest(deps),scoring_sha256=digest(policy),required_artifact_roles=['questions','case_results','results','native_field','log','reproducibility']),
        entrypoint_sha256=file_sha(SCRIPT),execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    return plan,origin


def launch():
    checked_dir(OUT,2**30,operation='物名原生场和回放留存')
    client=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    if client.request('/runs?method='+material.METHOD+'&limit=1')['total']:
        raise ValueError('This experiment is registered; inspect its receipt')
    plan,origin=prepare(client)
    acq=plan['acquisition']
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.,
        archive_decision='new_acquisition',archive_reason='Actual name-terminal residual missing in archived paired-plant tests; new prospective fruit genera. Earlier complete answers reused.',
        archive_source_run_id=origin,center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],
        seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return parent.layers.routine(args,suite='gpt5',archive_client=client,on_registered=registered)


def run():
    start=monotonic()
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json')
    policy=plan['analysis']['selection']
    if file_sha(Path(__file__))!=plan['entrypoint_sha256'] or file_sha(qp)!=plan['dataset']['content_sha256']:
        raise ValueError('Run identity changed')
    qs=lines(qp)
    files=[]
    def manifest(n,role):
        files.append(dict(path=n,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=files))
    for n,h in policy['artifacts'].items():
        if file_sha(OUT/n)!=h:
            raise ValueError('Registered analysis or material differs')
        shutil.copyfile(OUT/n,work/n)
        manifest(n,'reproducibility')
    with ZipFile(work/'repro-sources.zip','w',ZIP_DEFLATED) as z:
        for p in DEPENDENCIES:
            if file_sha(p)!=policy['dependencies'][p.name]:
                raise ValueError('Frozen implementation differs')
            z.write(p,'code/'+p.name)
        for item in read(work/'material.json')['held']:
            path=HERE.parent.parent/item['source']
            if file_sha(path)!=item['source_sha']:
                raise ValueError('External reference fields changed')
            z.write(path,'facts/'+path.name)
    manifest('repro-sources.zip','reproducibility')
    print(f'Native name capture 0/40, {len(qs)} original and new prompts, wall limit {BUDGET}s.',flush=True)
    clean=parent.layers.capture(work,qs,policy['choices'],manifest,start)
    _,folder=diagnosis.active_source()
    old={r['case_id']:r for r in lines(folder/'case_results.jsonl')}
    newidx=[i for i,q in enumerate(qs) if q['cohort']=='held']
    new=parent.finish_answers([qs[i] for i in newidx],[clean[i] for i in newidx])
    results={r['case_id']:dict(r,completion_source='fresh') for r in new}
    for i,q in enumerate(qs):
        if q['cohort']=='fit':
            ref=old[q['case_id']]
            results[q['case_id']]=dict(ref,first=clean[i][0],scores=clean[i][1],completion_source='previous private archive')
    ordered=[results[q['case_id']] for q in qs]
    write_questions(work/'case_results.jsonl',ordered)
    elapsed=monotonic()-start
    with threadpool_limits(limits=4):
        report=scoring.analyze(work,qs,ordered,policy['choices'],old,read(work/'b32-calibration.json'))
    for n in ('name-predictions.jsonl','site-colour-readouts.npz','same-red.json','name-fruit-3d.html'):
        manifest(n,'derived')
    save(work/'conclusion.json',dict(report,through_generation_seconds=elapsed,elapsed_seconds=monotonic()-start))
    print('All genus predictions, original observations and negative controls saved.',flush=True)


if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='launch':
        raise SystemExit(launch())
    elif stage=='worker':
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=BUDGET,check=True)
    elif stage=='compute':
        run()
    elif stage=='readback':
        loc=read(OUT/'run-location.json')
        rec=read(Path(loc['record'])/'server-receipt.json')
        if not rec['readback_verified'] or rec['archive_state']!='server_verified':
            raise ValueError('Invalid receipt')
        readback(Center(CENTER,TOKEN_FILE),OUT,loc['run_id'],rec)
