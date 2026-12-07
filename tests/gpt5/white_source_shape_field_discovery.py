"""Capture the frozen white open-discovery panel and retain exact original model fields."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from urllib.request import Request

import numpy as np

from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, GpuLease, assert_closed, bounded_engine,
    checked_dir, digest, file_sha, parent_receipt, read, save, snapshot, validate_plan, write_questions,
)
from run_c022_genus_frame_transfer import check_sealed
import white_source_shape_field_calibration as legacy
import white_source_shape_field_calibration_v2 as stable
from white_source_shape_field_preflight import OUT as PREFLIGHT, lines


OUT = PREFLIGHT.parent/'white_source_shape_field_discovery_v1'
SCRIPT = Path(__file__)
RUN = 'qwen14-white-source-shape-field-discovery-v1'
METHOD = 'qwen14-white-source-shape-field-discovery.v1'
LIMIT = 2400
PEAK = 16*2**30
ESTIMATED_BYTES_PER_ROW = 30504960


def center_space(center, estimated_new):
    storage = center.request('/api/admin/data/overview')['storage']
    disk = storage.get('disk') or {}
    free_bytes = disk.get('free')
    if type(free_bytes) is not int or free_bytes < estimated_new:
        raise ValueError(f'Private archive does not have {estimated_new} verified free bytes')
    return {'free_bytes':free_bytes,'estimated_new_bytes_with_upload_staging':estimated_new}


def prepare(archive, center, prior_gpu_seconds):
    if not 0 <= prior_gpu_seconds <= 3600-LIMIT:
        raise ValueError('Insufficient remaining budget in the rolling 24-hour window')
    if archive.request(f'/runs?method={METHOD}&limit=1')['total']:
        raise ValueError('Existing exact discovery registration requires resume rather than another acquisition')
    proof = {
        'frozen':parent_receipt(archive,PREFLIGHT,('protocol.json','frozen-contract.json','candidate-panel.jsonl')),
        'pilot_v1':parent_receipt(archive,legacy.OUT,('native-00.npz','questions.jsonl')),
        'pilot_v2':parent_receipt(archive,stable.OUT,('native-attribution-v2.npz','questions.jsonl','conclusion.json','protocol.json')),
    }
    if any(r['status']!='current_center_verified' for r in proof.values()):
        raise ValueError('All preregistration and reuse parents must pass private verification')
    passed = read(stable.OUT/'conclusion.json')
    if not passed['passed'] or not read(stable.OUT/'readback.json')['all_objects_read_back']:
        raise ValueError('A fully read-back successful V2 technical calibration is required')
    contract = read(PREFLIGHT/'frozen-contract.json')
    if snapshot(MDL)!=contract['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=contract['tokenizer_sha256']:
        raise ValueError('Local model identity differs')
    panel = lines(PREFLIGHT/'candidate-panel.jsonl')
    if len(panel)!=384 or digest(panel)!=contract['panel_sha256']:
        raise ValueError('Frozen discovery panel differs')
    pilot = {q['case_id']:q for q in lines(stable.OUT/'questions.jsonl')}
    if set(pilot)!=set(contract['pilot_case_ids']) or any(row!=pilot[row['case_id']] for row in panel if row['case_id'] in pilot):
        raise ValueError('Pilot reuse lacks exact input and positional identity')
    new = [r for r in panel if r['case_id'] not in pilot]
    batch = contract['batch']
    if len(new)!=368 or len(new)%batch:
        raise ValueError('Unexpected capture budget or geometry for remaining cases')
    projected = passed['elapsed_seconds']*(len(new)//batch)*1.20+30
    if projected > LIMIT:
        raise ValueError('Estimated GPU time exceeds the frozen acquisition budget')
    space = center_space(center,(len(new)+2*batch)*ESTIMATED_BYTES_PER_ROW)
    write_questions(OUT/'questions.jsonl',panel)
    code = file_sha(SCRIPT)
    qs = file_sha(OUT/'questions.jsonl')
    selection = {'parent_receipts':proof,'projection_seconds':round(projected,2),'gpu_limit_seconds':LIMIT,
                 'captured_rows':len(new),'reused_ids':list(pilot),'disk':space,'previous_gpu_seconds':prior_gpu_seconds,
                 'researcher_delegation':legacy.DELEGATION,'contract_sha256':digest(contract),
                 'capture_script_sha256':file_sha(Path(legacy.__file__)),'objective_script_sha256':file_sha(Path(stable.__file__)),
                 'scoring_scope':'Acquisition only. Do not read full mixed-case attributions to choose a graph until its discovery rules are frozen. Whole-family holdout is separate; all open exceptions are retained.'}
    plan = read(stable.OUT/'protocol.json')
    plan.update(title='白色同输出四臂全层双归因发现采集',
                objective='给白色来源对比保留逐题、逐位置的原生值和两种匹配归因。',
                principle='使用通过 v2 核验的原生 BF16，保留技术批和其余新场的原始身份。',
                hypothesis='可在批准的预算内获得完整同题数据，以检验共享和来源差异的神经元群。',
                alternatives='原首词重放漂移、时间超限、场缺测或归档不完整。',
                criteria='全部 384 道在相同 40 层、三个位置和两种目标上可追溯。逐题复现实际首 token。未覆盖时保留反例和各分片状态。',
                entrypoint_sha256=code,execution_args=['worker'])
    plan['dataset'] |= {'case_count':len(panel),'id':'white-source-shape-discovery-native-fields','revision':'v1-full-panel',
                         'content_sha256':qs,'questions_file_sha256':qs,'split_manifest_sha256':digest([r['case_id'] for r in panel]),
                         'exposure':'All 48 previously opened discovery families, of which 46 passed both frames. No external confirmation input.'}
    plan['acquisition'] |= {'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':qs,
                            'inputs_sha256':digest([r['input_ids'] for r in panel])}
    plan['analysis'] = {'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(selection),'selection':selection,
                         'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility','native_field']}
    validate_plan(plan)
    save(OUT/'run-permit.json',selection)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    for path in (Path(legacy.__file__),Path(stable.__file__)):
        shutil.copyfile(path,OUT/path.name)
    check = archive.preflight(plan)
    save(OUT/'preflight.json',check)
    reg = archive.start(check,RUN,'recapture','384 道已开题全层补场，严格复用 v1 与 v2 已验收的 16 道技术原值和归因。',proof['pilot_v2']['run_id'])
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Center recorded a different acquisition')
    save(OUT/'registration.json',reg)


def worker():
    start = monotonic()
    print('Starting white discovery: 0/368 new cases.',flush=True)
    import torch

    sys.path.insert(0,str(SCRIPT.resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress

    permit = read(OUT/'run-permit.json')
    contract = read(PREFLIGHT/'frozen-contract.json')
    panel = lines(OUT/'questions.jsonl')
    plan = read(OUT/'protocol.json')
    if (not (OUT/'registration.json').is_file() or file_sha(SCRIPT)!=plan['entrypoint_sha256'] or digest(contract)!=permit['contract_sha256'] or
        digest(panel)!=contract['panel_sha256'] or file_sha(Path(legacy.__file__))!=permit['capture_script_sha256'] or
        file_sha(Path(stable.__file__))!=permit['objective_script_sha256']):
        raise ValueError('The worker inputs differ from the registered capture')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 unavailable')
    reused = permit['reused_ids']
    new = [r for r in panel if r['case_id'] not in set(reused)]
    batch = contract['batch']
    proof = permit['parent_receipts']
    records = [{'case_id':i,'artifact_row':pos,
                'parent_native_values':{'run_id':proof['pilot_v1']['run_id'],'name':'native-00.npz','sha256':proof['pilot_v1']['files']['native-00.npz']},
                'parent_attribution':{'run_id':proof['pilot_v2']['run_id'],'name':'native-attribution-v2.npz','sha256':proof['pilot_v2']['files']['native-attribution-v2.npz']}}
               for pos,i in enumerate(reused)]
    save(OUT/'case_results.json',records)
    failures = []
    def no_fd(engine, layer, output, da, objective, first, palette):
        return [{} for _ in range(len(first))]

    with GpuLease():
        model = bounded_engine(Engine)()
        try:
            model.model.requires_grad_(False)
            for start_row in range(0,len(new),batch):
                elapsed = monotonic()-start
                if elapsed > LIMIT-30:
                    failures.append({'reason':'budget reserve reached','offset':start_row})
                    break
                checked_dir(OUT,(len(new)-start_row+batch)*ESTIMATED_BYTES_PER_ROW,operation='白色全层逐批保留')
                questions = new[start_row:start_row+batch]
                details,state,fields = legacy.capture(model,questions,contract,progress,monotonic(),
                                                       first_score=stable.first_score,local_check=no_fd)
                if fields is None:
                    failures.append(state | {'offset':start_row,'cases':details})
                    break
                name = f'white-native-{start_row//batch:02}.npz'
                with (OUT/name).open('xb') as stream:
                    np.savez_compressed(stream,ids=[r['case_id'] for r in questions],**fields)
                for i,row in enumerate(details):
                    row.pop('finite_difference',None)
                    records.append(row | {'artifact':name,'artifact_row':i})
                save(OUT/'case_results.json',records)
                count = start_row+batch
                elapsed = monotonic()-start
                print(f'New rows {count}/{len(new)}; elapsed {elapsed:.1f}s; ETA {elapsed*(len(new)-count)/count:.1f}s.',flush=True)
        finally:
            model.close()
    ids = Counter(row['case_id'] for row in records)
    save(OUT/'conclusion.json',{'passed':ids==Counter(row['case_id'] for row in panel) and not failures,
        'reused':len(reused),'captured':len(records)-len(reused),'total':len(panel),'failures':failures,
        'elapsed_seconds':round(monotonic()-start,2),'community_discovery_started':False})


def verify_archive(center, receipt):
    center.request('/api/test-archive/runs/'+RUN,public=True,expected=401)
    natives = [row for row in receipt['artifacts'] if row['role']=='native_field']
    if natives:
        center.request('/api/test-archive/objects/'+natives[0]['sha256'],public=True,expected=401)

    def verify(row):
        connection = Center(CENTER,TOKEN_FILE)
        path = '/api/test-archive/objects/'+row['sha256']
        request = Request(connection.origin+path,headers=connection.auth)
        hash_object = sha256()
        count = 0
        start = previous = monotonic()
        with connection.http.open(request,timeout=180) as response:
            if response.status!=200:
                raise ValueError('Private object download did not return HTTP 200')
            while chunk := response.read(2*2**20):
                hash_object.update(chunk)
                count += len(chunk)
                now = monotonic()
                if now-previous >= 45:
                    print(f'Readback {row["name"]}: {count}/{row["size"]} bytes, elapsed {now-start:.1f}s.',flush=True)
                    previous = now
        if count!=row['size'] or hash_object.hexdigest()!=row['sha256']:
            raise ValueError('Server bytes differ from receipt for '+row['name'])
        print(f'Verified {row["name"]}: {count} bytes.',flush=True)
        return row['name']

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify,receipt['artifacts']))
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    assert_closed(center)
    save(OUT/'readback.json',{'run_id':RUN,'receipt_sha256':receipt['receipt_sha256'],
         'archive_state':receipt['archive_state'],'all_objects_read_back':True,'objects':verified,
         'anonymous_status':401,'old_confirmations_and_v3_sealed':True,'external_participation':False})


def execute(stage, spent=None):
    checked_dir(OUT,PEAK if stage=='collect' else 128*2**20,operation='白色正式发现采集与归档')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    log = OUT/'worker.log'
    conclusion = OUT/'conclusion.json'
    if stage == 'collect':
        if not (OUT/'registration.json').is_file():
            if spent is None:
                raise ValueError('Record prior GPU time for the rolling budget before automatic approval')
            prepare(archive,center,spent)
        if log.exists() and not conclusion.exists():
            raise ValueError('A previous acquisition is unresolved. Do not reset the budget clock.')
        if not log.exists():
            start = monotonic()
            with log.open('x',encoding='utf-8') as stream:
                try:
                    rc = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'worker'],
                         stdout=stream,stderr=subprocess.STDOUT,timeout=LIMIT,check=False).returncode
                except subprocess.TimeoutExpired:
                    rc = 'timeout'
            if not conclusion.exists():
                save(conclusion,{'passed':False,'failure':rc,'elapsed_seconds':round(monotonic()-start,2)})
        print(read(conclusion),flush=True)
        return
    if not conclusion.is_file():
        raise ValueError('Do not archive while the data collection has no terminal status')
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol',SCRIPT.name:'script','worker.log':'log'}
    files.update(dict.fromkeys(('preflight.json','registration.json','run-permit.json',Path(legacy.__file__).name,Path(stable.__file__).name),'reproducibility'))
    if not (OUT/'case_results.json').exists():
        save(OUT/'case_results.json',[])
    files.update(dict.fromkeys(sorted({r['artifact'] for r in read(OUT/'case_results.json') if 'artifact' in r}),'native_field'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    path = OUT/'server-receipt.json'
    if not path.is_file():
        peak_upload = sum((OUT/name).stat().st_size for name, role in files.items() if role=='native_field')
        center_space(center,peak_upload+2*16*ESTIMATED_BYTES_PER_ROW)
    receipt = read(path) if path.is_file() else archive.submit(
        RUN,manifest,'completed' if read(conclusion)['passed'] else 'failed','白色双归因原场完整度、逐题反例和技术校准依赖。')
    if not (OUT/'readback.json').is_file():
        verify_archive(center,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('collect','worker','archive'))
    parser.add_argument('--prior-gpu-seconds',type=int)
    args = parser.parse_args()
    if args.stage == 'worker':
        worker()
    else:
        execute(args.stage,args.prior_gpu_seconds)


if __name__ == '__main__':
    main()
