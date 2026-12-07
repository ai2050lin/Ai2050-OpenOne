"""Measure the revised white behaviour panel after explicit researcher approval."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

from green_source_shape_technical import OUT as TECH, MDL, CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan, bounded_engine, GpuLease
from green_source_shape_behavior import ARMS, COLORS
from white_source_shape_roster_revision import OUT as SOURCE, PROPOSAL
from shared.dist_protocol.natural_register_runner import snapshot


OUT=SOURCE.parent/'white_source_shape_behavior_v1'
RUN='qwen14-white-source-shape-behavior-revised-v1'
METHOD='qwen14-white-source-shape-behavior-revised.v1'
LIMITS={'technical':120,'behavior':720}
WIDTH=96
BATCH=16
CAP=12


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def bind_roster():
    result=read(SOURCE/'conclusion.json')
    roster=SOURCE/'revised-white-roster.jsonl'
    hashes={'proposal_sha256':file_sha(SOURCE/PROPOSAL),'roster_sha256':file_sha(roster)}
    if any(result[k]!=v for k,v in hashes.items()) or not result['candidate_roster_complete']:
        raise ValueError('The reviewed white roster or proposal digest differs')
    q=rows(roster)
    by=defaultdict(dict)
    for r in q:
        key=(r['family_id'],r['frame'])
        if r['arm'] in by[key]:
            raise ValueError('Duplicate arm')
        by[key][r['arm']]=r
    if len(q)!=384 or len({r['case_id'] for r in q})!=384 or len(by)!=96 or len({k[0] for k in by})!=48:
        raise ValueError('Frozen size changed')
    for block in by.values():
        if set(block)!=set(ARMS) or len({r['noun'] for r in block.values()})!=1:
            raise ValueError('Invalid family packet')
        layouts={(len(r['input_ids']),tuple(r['noun_span']),r['attribute_position'],r['input_ids'][-1]) for r in block.values()}
        if len(layouts)!=1 or next(iter(layouts))[0]+CAP>WIDTH:
            raise ValueError('Frozen geometry changed')
        for a,b in (('recall','shape'),('copy','foil')):
            diff=[i for i,(x,y) in enumerate(zip(block[a]['input_ids'],block[b]['input_ids'])) if x!=y]
            if len(diff)!=1 or (a=='recall' and diff[0]!=block[a]['attribute_position']):
                raise ValueError('The single changed token differs')
    return q,hashes


def bind_approval(file, hashes):
    if file is None:
        raise ValueError('A researcher approval of the revised 14-minute proposal is required')
    approval=read(file)
    if any(approval.get(k)!=v for k,v in hashes.items()) or approval.get('limits_seconds')!=LIMITS:
        raise ValueError('Approval does not match the revised proposal, roster or budgets')
    if approval.get('decision')!='approved' or not isinstance(approval.get('researcher_message'),str) or not approval['researcher_message'].strip():
        raise ValueError('No researcher approval was recorded')
    return approval


def score(outcomes):
    families=defaultdict(dict)
    cells=defaultdict(Counter)
    for row in outcomes:
        text=row['output'].strip()
        has_colour=bool(set(re.findall(r'[a-z]+',text.casefold())) & set(COLORS))
        correct=row['eos'] and (bool(text) and not has_colour if row['arm']=='shape' else text==row['expected'])
        row['correct']=correct
        row['shape_color_leak']=has_colour if row['arm']=='shape' else None
        families[row['family_id']][row['frame'],row['arm']]=row
        cells[f"{row['frame']}/{row['arm']}"]['total']+=1
        cells[f"{row['frame']}/{row['arm']}"]['correct']+=correct
    joint=0
    expected={(f,a) for f in (0,1) for a in ARMS}
    for group in families.values():
        if set(group)!=expected:
            raise ValueError('Full frozen family outcomes required')
        if all(r['correct'] for r in group.values()) and all(group[f,'recall']['tokens'][0]==group[f,'copy']['tokens'][0] for f in (0,1)):
            joint+=1
    passed=len(families)==48 and len(cells)==8 and joint>=32 and all(c['correct']>=36 and c['total']==48 for c in cells.values())
    return {'passed':passed,'cells':dict(cells),'families':len(families),'joint_families':joint,
            'failures_by_source':dict(Counter(r['source_scope'] for r in outcomes if not r['correct']))}


def prepare(archive,approval,q,hashes):
    lookup=archive.request(f'/runs?method={METHOD}&limit=1')
    if lookup['total']:
        raise ValueError('This one-time revised behaviour budget has already been registered')
    source=parent_receipt(archive,SOURCE,('protocol.json','case_results.json','conclusion.json','revised-white-roster.jsonl',PROPOSAL))
    technical=parent_receipt(archive,TECH,('protocol.json','questions.jsonl','conclusion.json','case_results.json'))
    if source['status']!='current_center_verified' or not read(TECH/'conclusion.json')['passed']:
        raise ValueError('Required source or archived native calibration unavailable')
    original=read(SOURCE/'protocol.json')
    spec=original['acquisition']
    if snapshot(MDL)!=spec['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=spec['tokenizer_sha256']:
        raise ValueError('Local model or tokenizer digest differs from frozen acquisition')
    shutil.copyfile(SOURCE/'revised-white-roster.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(TECH/'questions.jsonl',OUT/'open-technical-questions.jsonl')
    code=file_sha(Path(__file__))
    acquisition_sha=file_sha(OUT/'questions.jsonl')
    old={'source':source,'technical_open_parent':technical,'approval':approval,'hashes':hashes,'budget':LIMITS}
    save(OUT/'centre-search.json',{'matches':lookup['total'],'sources':old})
    save(OUT/'run-permit.json',old)
    original.update(title='白色四臂修订题单的开放发现行为校准',objective='检验同 token 白色回忆和抄写能否同时配足形状和异色档案控制。',
        principle='两式四臂冻结；保留全词表贪心实际生成和自然结束。',hypothesis='48 个发现家族中的至少 32 个能在两套问法共同过门。',
        alternatives='词义和实际词色不匹配，题面选源出错，或形状仍报颜色。',criteria='八格各 36/48，且两式联合同词的家族至少 32。',
        dataset=original['dataset']|{'id':'white-source-shape-discovery-behavior','revision':'revised-v1','case_count':len(q),
            'content_sha256':acquisition_sha,'questions_file_sha256':acquisition_sha,'split_manifest_sha256':digest([r['family_id'] for r in q]),
            'exposure':'Opened discovery families plus five image-reference-only supplements. No untouched confirmation claim.'},
        acquisition=spec|{'questions_file_sha256':acquisition_sha,'entrypoint_sha256':code,'code_sha256':code,'inputs_sha256':digest([r['input_ids'] for r in q]),
            'generation':{'steps':CAP,'batch':BATCH,'width':WIDTH,'thinking':False},'capture':{'layers':[39],'readouts':['actual greedy output'],'boundary':'Native BF16 network, final output identity and completion; no neuron capture'}},
        analysis=original['analysis']|{'method_version':METHOD,'selection':old,'scoring_sha256':digest(old),'code_sha256':code},
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(original)
    save(OUT/'protocol.json',original)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    check=archive.preflight(original)
    save(OUT/'preflight.json',check)
    reg=archive.start(check,RUN,'new_acquisition','研究者已批准白色修订题单的 2＋12 GPU 分钟。','')
    assert reg['plan_sha']==digest(original)
    save(OUT/'registration.json',reg)


def worker(stage):
    import torch

    started=monotonic()
    print(f'Beginning white discovery {stage}.',flush=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    import object_color_source_transfer as original

    path='open-technical-questions.jsonl' if stage=='technical' else 'questions.jsonl'
    q=rows(OUT/path)
    width=208 if stage=='technical' else WIDTH
    batch=8 if stage=='technical' else BATCH
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Original CUDA BF16 required')
    with GpuLease(),torch.inference_mode(),patch.multiple(original,WIDTH=width,BATCH=batch):
        print(f'{stage}: 0/{len(q)} prompts, loading model, elapsed {monotonic()-started:.1f}s',flush=True)
        m=bounded_engine(Engine)()
        try:
            generated={r['case_id']:[] for r in q}
            eos=m.model.generation_config.eos_token_id
            terminal={eos} if isinstance(eos,int) else set(eos)
            active=[r|{'cohort':stage} for r in q]
            done=set()
            step_limit=1 if stage=='technical' else CAP
            generation_started=monotonic()
            for step in range(step_limit):
                if not active:
                    break
                for chunk in original.forward(m,active,generated,False):
                    z=m.logits(chunk['y'].cuda())
                    for r,k in zip(chunk['rows'],z.argmax(-1).tolist()):
                        generated[r['case_id']].append(k)
                        if k in terminal:
                            done.add(r['case_id'])
                active=[r for r in active if r['case_id'] not in done]
                elapsed=monotonic()-started
                remaining=(monotonic()-generation_started)*(step_limit-step-1)/(step+1)
                finished=len(q) if stage=='technical' else len(done)
                reserved=torch.cuda.memory_reserved()/2**20
                print(f'{stage}: {finished}/{len(q)} prompts, step {step+1}/{step_limit}, '
                      f'elapsed {elapsed:.1f}s, remaining at most about {remaining:.1f}s, '
                      f'CUDA reserved {reserved:.0f} MiB',flush=True)
                if stage=='technical':
                    count=sum(generated[r['case_id']][0]==r['actual_first'] for r in q)
                    save(OUT/'technical-result.json',{'passed':count==len(q)==8,'first_matches':count,'cases':len(q)})
                    return
                result=[]
                for r in q:
                    tokens=generated[r['case_id']]
                    ended=r['case_id'] in done
                    text=m.tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False)
                    result.append({k:r[k] for k in ('case_id','family_id','frame','arm','source_scope','expected','noun')}|
                                  {'eos':ended,'output':text,'tokens':tokens})
                save(OUT/'case_results.json',result)
            final=score(result)
            save(OUT/'case_results.json',result)
            save(OUT/'conclusion.json',final)
        finally:
            m.close()


def execute(archive,center,permit):
    q,hashes=bind_roster()
    approval=bind_approval(permit,hashes)
    checked_dir(OUT,16*2**30,operation='白色四臂开放行为校准')
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive,approval,q,hashes)
    elif read(OUT/'run-permit.json')['approval']!=approval:
        raise ValueError('Registered permit differs from execution request')
    for state in ('technical','behavior'):
        log=OUT/f'{state}.log'
        marker=OUT/('technical-result.json' if state=='technical' else 'conclusion.json')
        if log.exists() and not marker.is_file():
            raise ValueError('Earlier stage is unresolved; do not reset the budget clock')
        if not marker.is_file():
            with log.open('w',encoding='utf-8') as stream:
                try:
                    code=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__)),'worker',state],
                                         stdout=stream,stderr=subprocess.STDOUT,timeout=LIMITS[state],check=False).returncode
                except subprocess.TimeoutExpired:
                    code='timeout'
            if not marker.is_file():
                save(marker,{'passed':False,'failure':code})
        if not read(marker)['passed']:
            break
    tech=read(OUT/'technical-result.json')
    if not (OUT/'conclusion.json').is_file():
        save(OUT/'conclusion.json',{'passed':False,'stopped_at':'technical','technical':tech})
    if not (OUT/'case_results.json').is_file():
        save(OUT/'case_results.json',{'missing':'No completed behaviour rows. Stage log and technical result are retained.'})
    files={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','technical.log':'log'}
    if (OUT/'behavior.log').is_file():
        files['behavior.log']='log'
    files.update(dict.fromkeys(('centre-search.json','run-permit.json','preflight.json','registration.json','open-technical-questions.jsonl','technical-result.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in files.items()]})
    result=read(OUT/'conclusion.json')
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(
        RUN,manifest,'completed' if result['passed'] else 'failed','真实白色四臂行为状态，保留实际首词与未过门反例。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(result,flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('check','execute','worker'))
    p.add_argument('which',nargs='?',choices=LIMITS)
    p.add_argument('--permit',type=Path)
    args=p.parse_args()
    if args.stage=='check':
        q,h=bind_roster()
        print({'checked':len(q),'limits_seconds':LIMITS,**h})
        return
    if args.stage=='worker':
        if args.which is None or not (OUT/'registration.json').is_file() or not (OUT/'run-permit.json').is_file():
            raise ValueError('Worker requires an approved registered run')
        if args.which=='behavior' and not read(OUT/'technical-result.json')['passed']:
            raise ValueError('Run stopped at technical gate')
        worker(args.which)
        return
    execute(Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE),args.permit)


if __name__=='__main__':
    main()
