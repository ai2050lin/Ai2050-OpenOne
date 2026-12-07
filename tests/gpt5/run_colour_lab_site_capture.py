"""Execute Phase 3607 exactly once per approved stage and archive it privately."""

import argparse
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from colour_lab_missing_acquisition_audit import (
    BUDGET, CENTER, FROZEN, MODEL, OUT as APPROVAL, PARENT, RESULT, ROOT, SNAP, SOURCES, TOKEN_FILE,
    Center, Client, check_sealed, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan,
)
from colour_lab_site_capture_score import score
from colour_lab_site_capture_worker import SITES
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import canonical


BASE = RESULT/'colour_lab_site_capture_v1'
WORKER = Path(__file__).with_name('colour_lab_site_capture_worker.py')
PREFIX = 'colour-lab-c3607-real-attribute-v1-'
EXPECTED = {'draft-items.private.json':'681e4055d746425472a6bc5d73a903bb184305d14e8fcdfef1edfbf8db64fe1a',
            'coordinates':'b81bdb442e3b686b0b119d47c720462fac94750f0d9132b49f4a033642c2645f',
            'proposal':'79c0685eab2e6fec8dc8c88dad94cd6d70080eb5c1c557c863c3be3ed2eac6a2',
            'preflight':'check-6520c1cc03b09c8a954b2b87e4e846e3'}
AUDIT_RUN = 'colour-missing-audit-9c92acb065b264d5f'
AUDIT_RECEIPT = '1c374a6e7b2c8e22cd345a03b31ad812a194e43903b39e26cbfdfdee922f89dd'
CODE = [Path(__file__), WORKER, Path(__file__).with_name('colour_lab_site_capture_score.py'),
        Path(__file__).with_name('colour_coordinates_reuse.py'), Path(__file__).with_name('c022_bounded_bf16_reader.py'),
        ROOT/'tests/glm5/kv_bf_q14.py', ROOT/'tests/glm5/long_color_binding.py',
        Path(__file__).with_name('real_object_color_atlas.py')]


def assert_closed(center):
    check_sealed(center)
    for prior in ('c022-b28-b38-genus-frame-transfer-v1-independent','c022-goodfire-b28-real-gu-120-v1-independent',
                  'c022-native-local-write-and-choice-v1-confirmation'):
        center.request('/api/test-archive/runs/'+prior,expected=404)


def approved():
    from transformers import AutoTokenizer

    approval = read(APPROVAL/'approval-draft.json')
    draft = read(APPROVAL/'draft-protocol.private.json')
    frozen = PARENT/'frozen-coordinates.json'
    if (file_sha(APPROVAL/'draft-items.private.json')!=EXPECTED['draft-items.private.json']
            or file_sha(frozen)!=EXPECTED['coordinates'] or digest(draft)!=EXPECTED['proposal']
            or approval['preflight_id']!=EXPECTED['preflight'] or approval['budget_seconds']!=BUDGET or approval['gates']!=FROZEN):
        raise ValueError('Approved draft or coordinates changed')
    model_proof = read(BASE/'verified-model-snapshot.json')
    if model_proof['sha256']!=SNAP or Path(model_proof['path'])!=MODEL.resolve():
        raise ValueError('Full model snapshot verification is missing')
    for name,stamp in model_proof['files'].items():
        stat = (MODEL/name).stat()
        if stat.st_size!=stamp['size'] or stat.st_mtime_ns!=stamp['mtime_ns']:
            raise ValueError('A model file changed after full hash verification')
    if file_sha(MODEL/'tokenizer.json')!=draft['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    panels = read(APPROVAL/'draft-items.private.json')
    original = {r['case_id']:r for r in lines(SOURCES['shape']/'questions.jsonl')}
    enriched = {}
    for stage,rows in panels.items():
        enriched[stage] = []
        for r in rows:
            q = original[r['source_case_id']]
            seq = r['input_ids']; cue = r['sites']['cue']
            check = tokenizer.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=True,
                                                   add_generation_prompt=True,enable_thinking=False,return_dict=False)
            if (seq!=check or digest(seq)!=r['token_hash'] or cue!=q['changed_position'] or len(seq)!=len(q['input_ids'])
                    or seq[:cue+1]!=q['input_ids'][:cue+1] or (r['frame']==0 and seq!=q['input_ids'])
                    or r['continue_generation']!=(stage=='observation' and r['frame']==1)):
                raise ValueError('A prompt differs from its approved token and generation identity')
            if q['sites'][1]!=r['sites']['noun'] or q['sites'][3]!=r['sites']['answer']:
                raise ValueError('Incorrect noun or answer boundary')
            enriched[stage].append(r|{'span':q['span'],'other':q['other'],
                'sites':r['sites']|{'pre_name':q['sites'][0],'period':q['sites'][2]}})
    if {k:len(v) for k,v in enriched.items()}!={'technical':16,'observation':192}:
        raise ValueError('Approved stage sizes changed')
    return draft,enriched


def verify_source(archive):
    audit = archive.request('/runs/'+AUDIT_RUN+'/receipt?verify=true')
    if audit['receipt_sha256']!=AUDIT_RECEIPT or not audit['readback_verified']:
        raise ValueError('Phase 3607 source receipt changed')
    sources = read(APPROVAL/'source-verification.json')
    for role in ('main','shape'):
        prior = archive.request('/runs/'+sources[role]['run']+'/receipt?verify=true')
        if not prior['readback_verified'] or prior['receipt_sha256']!=sources[role]['receipt_sha256']:
            raise ValueError('Archived source acquisition changed: '+role)
        for name,expected in sources[role]['artifacts'].items():
            if file_sha(SOURCES[role]/name)!=expected:
                raise ValueError(f'Archived local source diverged: {role}/{name}')
    return {'audit_run':AUDIT_RUN,'audit_receipt':AUDIT_RECEIPT,'references':{k:sources[k] for k in ('main','shape')}}


def prepare(directory, stage, items, draft, code, source, permit, archive):
    directory.mkdir(exist_ok=False)
    target = directory/'questions.jsonl'
    with target.open('wb') as stream:
        for r in items:
            stream.write(canonical(r)+b'\n')
    for p in CODE:
        shutil.copyfile(p,directory/p.name)
    shutil.copyfile(PARENT/'frozen-coordinates.json',directory/'frozen-coordinates.json')
    shutil.copyfile(BASE/'verified-model-snapshot.json',directory/'verified-model-snapshot.json')
    shutil.copyfile(APPROVAL/'approval-draft.json',directory/'approval-draft.json')
    save(directory/'run-permit.json',permit)
    save(directory/'source-verification.json',source)
    save(directory/'code-manifest.json',code)
    environment = {k:version(k) for k in ('torch','transformers','safetensors','numpy','scipy')}
    environment.update(python=sys.version,device='local RTX 5080 CUDA BF16',weight_io='32 MiB bounded sequential host reads')
    save(directory/'environment.json',environment)
    run_id = PREFIX+stage
    qsha = file_sha(target)
    plan = draft|{'title':'无档案颜色真实属性词位置 · '+('技术核验' if stage=='technical' else '正式补采'),
                 'entrypoint_sha256':file_sha(WORKER),'execution_args':[stage],
                 'family_ids':sorted({r['family_id'] for r in items})}
    plan['dataset'] = draft['dataset']|{'revision':stage+'-approved-v1','case_count':len(items),'content_sha256':qsha,
        'questions_file_sha256':qsha,'split_manifest_sha256':digest({r['family_id']:r['partitions'] for r in items})}
    plan['acquisition'] = draft['acquisition']|{'entrypoint_sha256':file_sha(WORKER),'code_sha256':digest(code),
        'environment_sha256':file_sha(directory/'environment.json'),'questions_file_sha256':qsha,
        'inputs_sha256':digest([r['input_ids'] for r in items]),
        'generation':draft['acquisition']['generation']|{'continue_only_marked_long':True,'technical_prefill_only':stage=='technical'},
        'capture':draft['acquisition']['capture']|{'readouts':list(SITES)}}
    plan['analysis'] = draft['analysis']|{'method_version':run_id,'code_sha256':digest(code),
        'scoring_sha256':file_sha(Path(__file__).with_name('colour_lab_site_capture_score.py')),
        'selection':draft['analysis']['selection']|{'run_permit':permit,'material_unchanged':True}}
    validate_plan(plan)
    save(directory/'protocol.json',plan)
    before = archive.preflight(plan)
    save(directory/'preflight.json',before)
    if any({'same_acquisition_key','same_analysis_key'}.intersection(r['reasons']) for r in before['matches']):
        raise ValueError('An identical stage is already registered')
    registration = archive.start(before,run_id,'recapture',
        '按研究者批准的 Phase 3607 上限补齐真实属性词位置；原材料、行为及读出门不改。',AUDIT_RUN)
    save(directory/'registration.json',registration)
    if registration['plan_sha']!=digest(plan) or registration['state']!='running':
        raise ValueError('Live stage registration does not match the operational plan')
    print(f'Registered {run_id}, {len(items)} prompts, cap {permit["stage_seconds"]} seconds.',flush=True)


def archive_stage(center, archive, directory):
    status = read(directory/'stage-status.json')
    names = {'questions.jsonl':'questions','protocol.json':'protocol','conclusion.json':'results',
             'case_results.json':'case_results','native-field.npz':'native_field','worker.log':'log',
             'native-answers.json':'derived','pair-results.json':'derived','technical-cases.json':'derived'}
    for p in directory.iterdir():
        if p.suffix=='.py':
            names[p.name]='script'
        elif p.suffix=='.json' and p.name not in {'archive-files.json','server-receipt.json','readback.json'}:
            names.setdefault(p.name,'reproducibility')
    save(directory/'archive-files.json',{'schema':'research_test_files.v1','files':[
        {'path':n,'role':role,'retention':'important' if role=='native_field' else 'core'}
        for n,role in sorted(names.items()) if (directory/n).is_file()]})
    receipt = archive.submit(status['run_id'],directory/'archive-files.json',status['status'],
                             status.get('reason') or '补采结束。技术和行为门判定、逐题结果及未做步骤见结论。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Centre did not verify the private archive')
    readback(center,directory,status['run_id'],receipt)
    assert_closed(center)
    print(f'Private readback verified {len(receipt["artifacts"])} objects: {receipt["receipt_sha256"]}',flush=True)


def execute_stage(center,archive,stage,items,draft,code,source,lineage=None):
    directory = BASE/stage
    if directory.exists():
        if (directory/'stage-status.json').is_file() and not (directory/'readback.json').is_file():
            archive_stage(center,archive,directory)
        if (directory/'readback.json').is_file() and (directory/'conclusion.json').is_file():
            return read(directory/'conclusion.json')
        raise ValueError(f'{stage} has a saved attempt; refusing a second GPU run')
    assert_closed(center)
    center.request('/api/test-archive/runs/'+PREFIX+stage,expected=404)
    seconds = BUDGET[stage+'_gpu_seconds']
    permit = {'stage':stage,'stage_seconds':seconds,'total_seconds':BUDGET['total_gpu_seconds'],
              'approval':'user explicitly approved Phase 3607, 2+8 minutes, frozen materials and gates',
              'recorded_at':datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
              'frozen':EXPECTED,'technical_receipt':lineage,'no_native_intervention':True}
    prepare(directory,stage,items,draft,code,source,permit,archive)
    status = {'run_id':PREFIX+stage,'status':'completed','reason':None}
    with (directory/'worker.log').open('w',encoding='utf-8',buffering=1) as log:
        start = time.monotonic()
        try:
            subprocess.run([sys.executable,'-B','-u','-X','utf8',str(WORKER),str(directory)],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,timeout=seconds-1,check=True)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,OSError) as exc:
            status.update(status='failed',reason=f'CUDA worker {type(exc).__name__}: {exc}')
        status['worker_wall_seconds_upper_bound_on_gpu'] = round(time.monotonic()-start,3)
    if status['status']=='completed':
        try:
            conclusion = score(directory,stage)
        except Exception as exc:
            status.update(status='failed',reason=f'CPU scoring {type(exc).__name__}: {exc}')
    if status['status']=='failed':
        conclusion = {'stage':stage,'technical':{'passed':False},'behavior':None,'geometry':None,'failure':status['reason']}
        if not (directory/'case_results.json').exists():
            save(directory/'case_results.json',{'failure':status['reason'],'measured_partial_saved':(directory/'native-field.npz').is_file()})
        save(directory/'conclusion.json',conclusion)
    save(directory/'stage-status.json',status)
    print(status,flush=True)
    archive_stage(center,archive,directory)
    return conclusion


def run(cpu_only=False):
    checked_dir(BASE,2*2**30,operation='Qwen3-14B 属性词原场和归档')
    draft,panels = approved()
    if cpu_only:
        print('CPU preflight confirmed the frozen tokenizer, roster, boundaries and model identity.',flush=True)
        return
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    with GpuLease(BASE/'phase3607-execution.lock'):
        assert_closed(center)
        code = {p.relative_to(ROOT).as_posix():file_sha(p) for p in CODE}
        source = verify_source(archive)
        technical = execute_stage(center,archive,'technical',panels['technical'],draft,code,source)
        if not technical['technical']['passed']:
            print('Technical gate not passed. No observation-stage forward.',flush=True)
            return
        if read(BASE/'technical/code-manifest.json')!=code:
            raise ValueError('Observation runner differs from the accepted technical run')
        proof = read(BASE/'technical/readback.json')
        if not proof['all_objects_read_back']:
            raise ValueError('Private technical readback is required')
        execute_stage(center,archive,'observation',panels['observation'],draft,code,source,
                      {'run':proof['run_id'],'receipt_sha256':proof['receipt_sha256']})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only',action='store_true')
    run(parser.parse_args().cpu_only)
