"""Run the registered U16269 confirmation in layer-major cohorts, without lockbox access."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZIP_STORED, ZipFile

import numpy as np

import b39_role_execute as execution
import b39_role_native as native
import b39_role_panel as panel
import b39_role_score as scoring
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest

COHORT = 48
SUPPLEMENT_SOURCES = ()


def checked_calibration(client):
    folder = execution.BASE/'calibration'
    result = panel.read(folder/'conclusion.json')
    local = panel.read(folder/'server-receipt.json')
    remote = client.request('/runs/'+local['run_id']+'/receipt?verify=true')
    if (not result['technical_gate_passed'] or result.get('scientific_scores_computed')
            or result['freeze_sha256'] != panel.file_sha(panel.OUT/'freeze.json')
            or not remote['readback_verified'] or remote['receipt_sha256'] != local['receipt_sha256']
            or not any(f['name']=='conclusion.json' and f['sha256']==panel.file_sha(folder/'conclusion.json')
                       for f in remote['artifacts'])):
        raise PermissionError('no passed and readback-verified calibration for this freeze')
    return panel.file_sha(folder/'conclusion.json')


def register_confirm(client, stage, directory, rows, calibration):
    files = [Path(__file__), Path(execution.__file__), Path(native.__file__), Path(panel.__file__),
             Path(scoring.__file__), execution.HERE/'c022_bounded_bf16_reader.py',
             panel.ROOT/'tests/glm5/kv_bf_q14.py', panel.DESIGN, *SUPPLEMENT_SOURCES]
    design, sources, runtime = execution.plan_for(stage, rows, files, calibration)
    design['acquisition']['generation']['layer_major_cohort'] = COHORT if stage == 'natural' else 4
    directory.mkdir(parents=True, exist_ok=True)
    save(directory/'protocol.json', design)
    save(directory/'reproducibility.json', {'sources':sources,'runtime':runtime,
                                           'calibration_sha256':calibration,'binding':panel.file_sha(panel.OUT/'freeze.json')})
    for file in files:
        shutil.copyfile(file, directory/file.name)
    shutil.copyfile(panel.OUT/'confirm.jsonl', directory/'questions.jsonl')
    check = client.preflight(design)
    save(directory/'preflight.json', check)
    if any({'same_acquisition_key','same_analysis_key'}.intersection(item['reasons']) for item in check['matches']):
        raise ValueError('same confirmed acquisition is already registered')
    run_id = execution.EXPID+'-'+stage
    r = client.start(check,run_id,'new_acquisition',
                     '开放旧题的剂量及逐位恢复校准已过门；本运行只用冻结确认集。')
    if r['id'] != run_id or r['state'] != 'running' or r['plan_sha'] != digest(design):
        raise ValueError('formal registration does not match confirmation plan')
    save(directory/'registration.json', r)
    save(directory/'approval.json', dict(action='execute-U16269', split='confirm', stage=stage,
              freeze_sha256=panel.file_sha(panel.OUT/'freeze.json'), preflight_id=check['preflight_id'],
              server_run_id=run_id, max_seconds=execution.LIMITS[stage],
              researcher_approval='explicit current user approval, confirmation only, contingent on calibration'))
    print(f'{stage} registered {run_id}; {len(check["matches"])} preflight matches', flush=True)
    return run_id


def prepare(engine, rows):
    t = engine.t
    lengths = t.tensor([len(row['input_ids']) for row in rows],device='cuda')
    ids = t.tensor([[engine.tok.pad_token_id]*(panel.PAD-len(row['input_ids']))+row['input_ids'] for row in rows],
                   device='cuda')
    index = t.arange(panel.PAD,device='cuda')
    real = index[None] >= (panel.PAD-lengths[:,None])
    pos = (real.cumsum(-1)-1).masked_fill(~real,1)
    attention = real[:,None,None,:] & (index[None,:]<=index[:,None])[None,None]
    return dict(rows=rows, lengths=lengths, real=real, pos=pos, attention=attention,
                x=engine.decoder.embed_tokens(ids).cpu(), cache=[])


def cohort_forward(engine, packs, clock):
    for k in range(39):
        clock()
        with engine.block(k) as block:
            for data in packs:
                x = data['x'].cuda()
                q,key,value = engine.qkv(block,x,engine.rope(x,data['pos']))
                output = engine.attention(block,q,key,value,data['attention'])
                data['x'] = engine.residual(block,x,output).cpu()
                data['cache'].append((key.cpu(),value.cpu()))
    with engine.block(39) as block:
        for data in packs:
            post,mid,gu = native.unit_forward(engine,block,data['x'].cuda(),data['attention'],data['pos'],data['cache'])
            residue = (post+block.mlp.down_proj(mid))[:,-1].clone()
            scores = engine.logits(residue)
            data['fields'] = dict(native_g_h_u_a=native.rendered_np(gu), residual_clean=native.rendered_np(residue),
                                  logits_clean=native.rendered_np(scores))
            data['selected'] = scores.argmax(-1).tolist()
            data['alive'] = [True]*native.BATCH
            data['emitted'] = [[] for _ in range(native.BATCH)]


def cohort_greedy(engine, packs, clock):
    t = engine.t
    for step in range(8):
        active = []
        for pack in packs:
            for j, token in enumerate(pack['selected']):
                if pack['alive'][j]:
                    pack['emitted'][j].append(token)
                    pack['alive'][j] = token not in panel.EOS
            if any(pack['alive']):
                active.append(pack)
        if not active or step == 7:
            return
        for data in active:
            data['x'] = engine.decoder.embed_tokens(t.tensor(data['selected'],device='cuda')[:,None]).cpu()
            data['decode_pos'] = (data['lengths']+step)[:,None]
            data['visible'] = t.cat((data['real'],t.ones((native.BATCH,step+1),dtype=t.bool,device='cuda')),
                                    dim=1)[:,None,None,:]
        for k in range(40):
            clock()
            with engine.block(k) as block:
                for data in active:
                    x = data['x'].cuda()
                    q,key,value = engine.qkv(block,x,engine.rope(x,data['decode_pos']))
                    key = t.cat((data['cache'][k][0].cuda(),key),dim=2)
                    value = t.cat((data['cache'][k][1].cuda(),value),dim=2)
                    data['x'] = engine.residual(block,x,engine.attention(block,q,key,value,data['visible'])).cpu()
                    data['cache'][k] = (key.cpu(),value.cpu())
        for data in active:
            data['selected'] = engine.logits(data['x'].cuda()[:,-1]).argmax(-1).tolist()


def save_pack(work, engine, index, data, estimates):
    records = []
    fields = data['fields']
    for j, row in enumerate(data['rows']):
        rec = {name:row[name] for name in ('case_id','case','input_sha256','gold')}
        rec.update(zip(('G','H','U','A'),map(float,fields['native_g_h_u_a'][j]),strict=True))
        tokens = data['emitted'][j]
        rec.update(answer=engine.tok.decode(tokens,skip_special_tokens=True), ended=not data['alive'][j],
                   tokens=tokens, forecast=estimates[row['case_id']])
        records.append(rec)
    stem = work/f'natural-{index:04d}'
    text = stem.with_suffix('.json')
    raw = stem.with_suffix('.npz')
    pack = io.BytesIO()
    np.savez_compressed(pack,**fields)
    panel.atomic(raw,pack.getvalue())
    panel.atomic(text,panel.canonical(records))
    commit = dict(index=index, records=panel.file_sha(text), scores=panel.file_sha(raw))
    panel.atomic(stem.with_suffix('.sha.json'),panel.canonical(commit))
    return commit


def natural_capture(rows, approval, directory):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    work = panel.OUT/'confirm-run'
    work.mkdir(exist_ok=True)
    permit = native.validate_approval(panel.OUT,'confirm','natural',approval)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or snapshot(panel.MODEL)!=panel.SNAPSHOT:
        raise RuntimeError('frozen CUDA BF16 snapshot unavailable')
    marker = panel.verified_manifest()
    estimates = native.forecasts(rows,panel.read(panel.OUT/'predictor.json'),marker['answers'])
    chunks = []
    started = time.monotonic()
    binding = dict(stage='natural',split='confirm',freeze_sha256=permit['freeze_sha256'],
                   approval_sha256=panel.file_sha(approval),server_run_id=permit['server_run_id'])
    binding_path = work/'natural-binding.json'
    if binding_path.exists() and panel.read(binding_path) != binding:
        raise ValueError('resumed stage has a different authorization')
    if not binding_path.exists():
        panel.atomic(binding_path,panel.canonical(binding))
    with GpuLease(), torch.inference_mode(), execution.timed(directory/'worker.log',permit['max_seconds']) as (clock,emit):
        engine = bounded_engine(Engine)()
        try:
            for start in range(0,len(rows),COHORT):
                clock()
                panel.check_write(work,100*2**20,operation='U16269 确认分片')
                cohort = rows[start:start+COHORT]
                packs = []
                commits = {}
                for offset in range(0,len(cohort),native.BATCH):
                    index = (start+offset)//native.BATCH
                    stem = work/f'natural-{index:04d}'
                    checkpoint = stem.with_suffix('.sha.json')
                    if checkpoint.exists():
                        commits[index] = panel.read(checkpoint)
                        if (commits[index]['records']!=panel.file_sha(stem.with_suffix('.json'))
                                or commits[index]['scores']!=panel.file_sha(stem.with_suffix('.npz'))):
                            raise ValueError('committed natural chunk changed')
                    else:
                        data = prepare(engine,cohort[offset:offset+native.BATCH])
                        data['index'] = index
                        packs.append(data)
                emit(f'natural {start}/{len(rows)} awaiting {len(packs)} batches; CUDA bytes={torch.cuda.memory_allocated()}')
                if packs:
                    cohort_forward(engine,packs,clock)
                    cohort_greedy(engine,packs,clock)
                    for data in packs:
                        commits[data['index']] = save_pack(work,engine,data['index'],data,estimates)
                chunks.extend(commits[index] for index in sorted(commits))
                n = start+len(cohort)
                seconds = time.monotonic()-started
                emit(f'natural {n}/{len(rows)} ETA={seconds*(len(rows)-n)/n:.1f}s peak CUDA bytes={torch.cuda.max_memory_allocated()}')
        finally:
            engine.close()
    panel.atomic(work/'natural-done.json',panel.canonical(binding|{'chunks':chunks}))


def collect_archive(stage,directory,result):
    work = panel.OUT/'confirm-run'
    status = 'completed' if result.get('executed_to_completion') else 'failed'
    case_records = []
    paths = sorted(work.glob(f'{stage}-[0-9][0-9][0-9][0-9].sha.json'))
    for first in range(0,len(paths),16):
        bundle = directory/f'{stage}-native-{first//16:02d}.zip'
        with ZipFile(bundle,'w',compression=ZIP_STORED) as out:
            for path in paths[first:first+16]:
                record = panel.read(path)
                stem = f'{stage}-{record["index"]:04d}'
                for filename,key in ((stem+'.json','records'),(stem+'.npz','scores'),(path.name,None)):
                    source = work/filename
                    if key and panel.file_sha(source) != record[key]:
                        raise ValueError('cannot archive modified output')
                    out.write(source,arcname=filename)
                case_records.extend(dict(row,capture_chunk=stem+'.npz',capture_bundle=bundle.name)
                                    for row in panel.read(work/(stem+'.json')))
    panel.atomic(directory/'case_results.jsonl',b''.join(panel.canonical(r) for r in case_records))
    save(directory/'conclusion.json',result)
    return status


def execute(stage):
    client = execution.connection()
    calibration = checked_calibration(client)
    rows = panel.panel_for_read(panel.OUT,'confirm')
    directory = panel.check_write(execution.BASE/f'confirm-{stage}',6*2**30,operation='U16269 确认')
    if stage=='native' and not panel.read(panel.OUT/'confirm-run/natural-score.json')['natural']['passed']:
        raise PermissionError('frozen natural gate did not pass')
    reg_file = directory/'registration.json'
    if reg_file.exists():
        run_id = panel.read(reg_file)['id']
        if (directory/'conclusion.json').exists() or client.request('/runs/'+run_id).get('state')!='running':
            raise FileExistsError('check existing confirmation record rather than registering a duplicate')
    else:
        run_id = register_confirm(client,stage,directory,rows,calibration)
    try:
        if stage=='natural':
            natural_capture(rows,directory/'approval.json',directory)
        else:
            with (directory/'worker.log').open('a',encoding='utf-8',buffering=1) as stream, redirect_stdout(stream):
                native.run(panel.OUT,'confirm','native',directory/'approval.json',None)
        name = 'natural' if stage=='natural' else 'final'
        scoring.score(panel.OUT,'confirm',name,None)
        file = 'natural-score.json' if stage=='natural' else 'conclusion.json'
        result = panel.read(panel.OUT/'confirm-run'/file) | {'executed_to_completion':True}
    except Exception as exc:
        result = dict(executed_to_completion=False,error_type=type(exc).__name__,error=str(exc),split='confirm')
        if not (directory/'worker.log').exists():
            (directory/'worker.log').write_text(str(exc)+'\n',encoding='utf-8')
    status = collect_archive(stage,directory,result)
    execution.receipt(client,directory,run_id,status,{'executed_to_completion':result['executed_to_completion'],
        'natural_gate':result.get('natural',{}).get('passed'), 'all_passed':result.get('all_passed'),
        'lockbox_access':False, 'failure':result.get('error')})
    print(result if not result['executed_to_completion'] else
          {'natural_passed':result['natural']['passed'],'all_passed':result['all_passed']},flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('natural','native'))
    execute(cli.parse_args().stage)
