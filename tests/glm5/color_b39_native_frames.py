"""Fixed direct-question replication of previously frozen B39 units, with optional conflicting draft."""
from pathlib import Path
import random
import shutil
import sys
import numpy as np

import color_b39_boundary as study
from color_b39_boundary import ROOT, late, prior, previous, read, save, file_sha, digest
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import validate_plan

ENTRY=ROOT/'tests/glm5/color_b39_native_frames.py'
OUT=ROOT/'tests/glm5/result/color_b39_direct_14b_v1'
PARENT=study.OUT/'run-storage/scratch/routine/run-5ptci2yp'
FRAMES=('inspection','dispatch')
SEED=3119215


def versions():
    return study.sources()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def parent():
    # The first run technically archived the very same gradient and identities.
    first=PARENT.parent/'run-sx2czmwv'
    proof=read(first/'server-receipt.json')
    known={v['name']:v['sha256'] for v in proof['artifacts']}
    if (proof['archive_state']!='server_verified' or not proof['readback_verified'] or
        any(known[k]!=file_sha(PARENT/k) for k in ('candidate.json','questions.jsonl'))):
        raise ValueError('frozen verified candidate or question identities differ')
    candidate=read(first/'candidate.json')
    with np.load(PARENT/'diagnostic-attribution.npz',allow_pickle=False) as raw:
        ranks=np.argsort(-raw['scores'],kind='stable')[:64]
        if ranks.tolist()!=candidate['units'] or raw['scores'][ranks].tolist()!=candidate['attribution']:
            raise ValueError('full-shape attribution differs for the frozen candidates')
    used=['candidate.json','diagnostic-attribution.npz','diagnostic-b39.npz','diagnostic-screen.json',
          'questions.jsonl','case_results.jsonl','conclusion.json']
    # Validate the corrected local diagnostic against independently archived full-layer interventions.
    late.partial_artifacts()
    old=next(r for r in previous.load_lines(late.PARTIAL/'case_results.jsonl') if r['case_id']==late.FLIP)
    current=next(r for r in previous.load_lines(PARENT/'case_results.jsonl') if r['case_id']==late.FLIP)
    arm=current['conditions']['diagnostic']['arms']['whole']
    for key,other in (('m','B39_whole'),('control','B39_whole_control')):
        if arm[key]!=old['diagnostic']['margin'][other]:
            raise ValueError('native whole-layer anchor differs')
    return proof,{v:file_sha(PARENT/v) for v in used}


def material(tokenizer):
    prior_rows=previous.load_lines(PARENT/'questions.jsonl')
    diagnostics=[row for row in prior_rows if row['panel']=='diagnostic']
    output=list(diagnostics)
    for index,frame in enumerate(FRAMES):
        for i in range(32):
            code=785000+index*1000+i
            family=f'b39direct-{frame}-{i:03d}'
            notes=random.Random(SEED+code).sample(prior.NOTES,len(prior.NOTES))
            target=i//4%2
            early=bool(i%2)
            length=('standard','extended')[i//2%2]
            pair=[]
            for arm in range(2):
                hues=prior.COLORS[::-1] if arm^(i//8%2) else prior.COLORS
                q=prior.prompt_for(tokenizer,code,target,hues,notes,length,'register' if index==0 else 'dispatch',early)
                cue=q['labels'][target]
                rival=('红','蓝')[i//4%2^i//16%2]
                difficulty=('clear','unsigned','conflicting','correction')[i//8]
                note={'clear':'归档员已经封存附件。','unsigned':f'门岗草稿提到{rival}色，未签名。',
                      'conflicting':f'未核对的便签称 {cue} 是{rival}色。',
                      'correction':f'手抄便签曾把 {cue} 写作{rival}色；复核以原单为准。'}[difficulty]
                ask=(f'按原始登记，编号 {cue} 的箱体是什么颜色？只写颜色，不写说明。' if index==0 else
                     f'从已归档的工单查出 {cue} 的外壳标记。答案只写颜色，不写说明。')
                lines=q['input'].splitlines()[:-1]
                while True:
                    text='\n'.join([*lines,note,ask])
                    prompt=tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    ids=tokenizer.encode(prompt,add_special_tokens=False)
                    if len(ids)<=late.PAD-6:
                        break
                    if lines[-1] not in notes:
                        raise ValueError('no neutral trailing sentence available')
                    lines.pop()
                edge=max(q['token']['regions']['record1'])+1
                if ids[:edge]!=q['token']['ids'][:edge] or not 480<=len(ids)<=late.PAD-6:
                    raise ValueError(f'archive alignment or length changed {family} {len(ids)}')
                q.update(case_id=f'{family}-{arm}',family_id=family,panel=frame,split=frame,arm=arm,
                    length=length,early=early,assigned=hues,expected=hues[target],target=target,
                    difficulty=difficulty,choices=diagnostics[0]['choices'],input=text,prompt=prompt)
                q['token'].update(ids=ids,read=len(ids)-1)
                pair.append(q)
            prior.validate_pair(pair)
            output.extend(pair)
    old={digest(r['token']['ids']) for p in (late.PARENT/'questions.jsonl',late.OUT/'questions.jsonl',PARENT/'questions.jsonl')
         for r in previous.load_lines(p)}
    fresh=[digest(r['token']['ids']) for r in output if r['panel'] in FRAMES]
    assert len(set(fresh))==128 and not old.intersection(fresh)
    return output


def prepare():
    from transformers import AutoTokenizer
    from deploy.test_archive_client import runtime_identity
    checked_dir(OUT,2*2**30,operation='B39 新问句复测')
    proof,files=parent()
    src=read(PARENT/'protocol.json')
    rows=material(AutoTokenizer.from_pretrained(prior.MODEL,local_files_only=True))
    prior.jsonl(OUT/'questions.jsonl',rows)
    sha=file_sha(OUT/'questions.jsonl')
    code=versions()
    rules=src['analysis']['selection']|dict(source_files=code,frames=FRAMES,
        frozen_candidate=digest(read(PARENT/'candidate.json')),reuse_run=read(PARENT/'conclusion.json')['run_id'],reuse_receipt=proof['receipt_sha256'],
        candidate_verified_run=proof['run_id'],local_calibration='original full manifest pending center capacity; local bytes and verified original whole-arm checked',
        reuse_files=files,challenge='four fixed draft conditions; every family keeps its draft and question constant across the two color assignments')
    plan=src|dict(title='B39 固定单元直接提问复测，原单与未签草稿',
        objective='在复述式问句未过行为门后，用独立编号和两套直接问句复测相同冻结的颜色选词机制。',
        principle='精确复用已核验的原题定位和原生干预。重新生成直接提问和等长最小对，只改两条原单的颜色，分列天然、改读与插值临界。',
        dataset=src['dataset']|dict(id='color-b39-direct',revision='2-entry-identity',questions_file_sha256=sha,content_sha256=sha,
            split_manifest_sha256=digest([(r['case_id'],r['panel']) for r in rows]),exposure='only the two reused calibration cases were seen; new identifiers, questions and original/draft combinations'),
        acquisition=src['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([r['token']['ids'] for r in rows]),
            code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),seed=SEED),
        analysis=src['analysis']|dict(selection=rules,code_sha256=digest(code),scoring_sha256=digest(rules)),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(digest(plan),flush=True)


def reuse(work,run,report,records,artifacts,plan,rows):
    proof,files=parent()
    cfg=plan['analysis']['selection']
    if files!=cfg['reuse_files'] or proof['receipt_sha256']!=cfg['reuse_receipt']:
        raise ValueError('verified calibration changed after freeze')
    old=read(PARENT/'conclusion.json')
    if not old['numeric']['diagnostic']['passed'] or digest(old['candidate'])!=cfg['frozen_candidate']:
        raise ValueError('calibration or candidate not valid')
    expected=[r for r in rows if r['panel']=='diagnostic']
    assert expected==[r for r in previous.load_lines(PARENT/'questions.jsonl') if r['panel']=='diagnostic']
    for name,role in (('candidate.json','derived'),('diagnostic-screen.json','derived'),
                      ('diagnostic-attribution.npz','native_field'),('diagnostic-b39.npz','native_field')):
        shutil.copyfile(PARENT/name,work/name)
        artifacts.append(dict(path=name,role=role,retention='important'))
    for r in previous.load_lines(PARENT/'case_results.jsonl'):
        if r['panel']=='diagnostic':
            records[r['case_id']]=r|dict(run_id=run,reused_run_id=old['run_id'])
    report.update(candidate=old['candidate'],candidate_sha256=cfg['frozen_candidate'],reused=old['run_id'])
    for k in ('numeric','effects'):
        report[k]['diagnostic']=old[k]['diagnostic']
    print('reused verified calibration and candidate',cfg['frozen_candidate'],flush=True)
    return old['candidate']


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        study.collect(frames=FRAMES,version_fn=versions,reuse=reuse)
    else:
        raise SystemExit('expected prepare or collect')
