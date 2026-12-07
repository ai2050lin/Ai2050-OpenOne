"""Capture native white-panel attribution and verify the frozen calibration gate."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np

from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, GpuLease, assert_closed, block,
    bounded_engine, checked_dir, digest, file_sha, parent_receipt, read, readback,
    save, snapshot, validate_plan, write_questions,
)
from white_source_shape_field_preflight import OUT as PARENT, lines


OUT = PARENT.parent/'white_source_shape_field_calibration_v1'
SCRIPT = Path(__file__)
RUN = 'qwen14-white-source-shape-field-calibration-v1'
METHOD = 'qwen14-white-source-shape-field-calibration.v1'
STAGE = 'pilot_gpu_seconds'
DELEGATION = '请自动审批，不要经过我的同意'


def prepare(archive):
    if archive.request(f'/runs?method={METHOD}&limit=1')['total']:
        raise ValueError('Use the existing calibration registration')
    proof = parent_receipt(archive, PARENT, ('protocol.json','frozen-contract.json','candidate-panel.jsonl','conclusion.json'))
    if proof['status'] != 'current_center_verified':
        raise ValueError('Verified open preflight required')
    frozen = read(PARENT/'frozen-contract.json')
    if snapshot(MDL) != frozen['model_snapshot'] or file_sha(MDL/'tokenizer.json') != frozen['tokenizer_sha256']:
        raise ValueError('Local model identity differs')
    material = lines(PARENT/'candidate-panel.jsonl')
    if digest(material) != frozen['panel_sha256']:
        raise ValueError('Frozen panel changed')
    cut = set(frozen['pilot_case_ids'])
    rows = [row for row in material if row['case_id'] in cut]
    if len(rows) != frozen['batch'] or len(cut) != len(rows):
        raise ValueError('Frozen pilot is incomplete')
    write_questions(OUT/'questions.jsonl', rows)
    question_sha = file_sha(OUT/'questions.jsonl')
    code = file_sha(SCRIPT)
    permit = {'authorization': DELEGATION, 'scope': 'one private local calibration',
              'contract_sha256': digest(frozen), 'questions_sha256': question_sha,
              'pilot_gpu_seconds': frozen[STAGE], 'run_id': RUN,
              'dependency_sha256': {name:file_sha(SCRIPT.with_name(name)) for name in (
                     'green_source_shape_technical.py','c022_bounded_bf16_reader.py','white_source_shape_field_preflight.py')},
              'parent': proof}
    plan = read(PARENT/'protocol.json')
    plan.update(title='白色四臂同题的全层 BF16 双归因技术核验',
                objective='复现实际首词，并验收三位置原值和两种梯度在单批内的正确性与耗时。',
                principle='逐块冻结权重，保存全前缀输入，原生反传后读取预注册位置并在末层做数值对照。',
                hypothesis='两种目标都可以在有限显存及四分钟上限内可靠采集。',
                alternatives='预填形状漂移、精度偏差、分块回传不一致、共享内存溢出。',
                criteria=frozen['pilot_gate'],entrypoint_sha256=code,execution_args=['worker'])
    plan['dataset'] |= {'id':'white-source-shape-native-field-pilot','case_count':len(rows),
        'content_sha256':question_sha,'questions_file_sha256':question_sha,
        'split_manifest_sha256':digest([row['case_id'] for row in rows]), 'exposure':'Two opened families, calibration only'}
    plan['acquisition'] |= {'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':question_sha,
        'inputs_sha256':digest([row['input_ids'] for row in rows]),
        'generation':{'steps':1,'batch':frozen['batch'],'width':frozen['width'],'thinking':False},
        'capture':{'layers':frozen['blocks'],'readouts':frozen['sites'],'boundary':'Three sites of BF16 G/U/A and residual; two signed full-prefix attribution objectives.'}}
    plan['analysis'] = {'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(frozen),
        'selection':frozen | {'permit':permit}, 'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility','native_field']}
    validate_plan(plan)
    save(OUT/'run-permit.json', permit)
    save(OUT/'protocol.json', plan)
    save(OUT/'centre-search.json', proof)
    shutil.copyfile(SCRIPT, OUT/SCRIPT.name)
    check = archive.preflight(plan)
    save(OUT/'preflight.json', check)
    reg = archive.start(check,RUN,'recapture','仅补开放原题的跨层双归因技术核验，按自动委托控制时长。', proof['run_id'])
    if reg['plan_sha'] != digest(plan):
        raise ValueError('Calibration registration differs from frozen plan')
    save(OUT/'registration.json', reg)


def numerical_check(engine, layer, y, da, objective, first, palette):
    t = engine.t
    g = da[:, -1].detach().float()
    units = g.abs().argmax(-1)
    grad = g.gather(1,units[:, None])[:, 0]
    directions = layer.mlp.down_proj.weight[:, units].T.float()
    eps = .125
    native = y[:, -1].detach().float()
    r = t.stack((native+eps*directions,native-eps*directions))
    norm = engine.decoder.norm
    hidden = norm.weight.float()*r*(r.square().mean(dim=-1,keepdim=True)+norm.variance_epsilon).rsqrt()
    head = engine.model.lm_head.weight
    if objective == 0:
        denominator = t.full(hidden.shape[:2],-t.inf,device=hidden.device)
        for w in head.split(16384):
            denominator = t.logaddexp(denominator,(hidden @ w.float().T).logsumexp(-1))
        score = (hidden*head[first].float()).sum(-1)-denominator
    else:
        score = (hidden @ head[palette['white']].float().T).logsumexp(-1) - (hidden @ head[palette['gray']].float().T).logsumexp(-1)
    finite_diff = (score[0]-score[1])/(2*eps)
    return [{'unit':i,'gradient':g,'fd':v,'passed':g*v>0 and abs(g-v)<=max(.20,.25*abs(v))}
            for i,g,v in zip(units.tolist(),grad.tolist(),finite_diff.tolist())]


def capture(engine, rows, contract, progress, started, *, first_score=None, local_check=numerical_check):
    t = engine.t
    width = contract['width']
    index = t.arange(len(rows),device='cuda')
    pads = [width-len(row['input_ids']) for row in rows]
    ids = t.tensor([[engine.tok.pad_token_id]*pad+row['input_ids'] for row,pad in zip(rows,pads)],device='cuda')
    valid = t.arange(width,device='cuda')[None]>=t.tensor(pads,device='cuda')[:,None]
    position = (valid.cumsum(-1)-1).masked_fill(~valid,0)
    mask = valid[:,None,None,:]&t.ones((width,width),device='cuda',dtype=t.bool).tril()
    sites = t.tensor([[pad+i for i in row['token_sites']] for pad,row in zip(pads,rows)],device='cuda')
    unit_shape = (len(rows),40,3,17408)
    fields = {k:np.empty(unit_shape,dtype=np.uint16) for k in ('g','u','a')}
    fields['residual'] = np.empty((len(rows),41,3,5120),dtype=np.uint16)
    fields['attribution'] = np.empty((len(rows),2,40,3,17408),dtype=np.float32)
    inputs = []
    palette = contract['palette']

    def bits(x):
        return x.detach().contiguous().view(t.uint16).cpu().numpy()

    with t.no_grad():
        x = engine.decoder.embed_tokens(ids)
        fields['residual'][:,0] = bits(x[index[:,None],sites])
        for b in contract['blocks']:
            inputs.append(x.cpu())
            with engine.block(b) as layer:
                x, gua = block(engine,layer,x,mask,position)
            for key, values in zip(('g','u','a'),gua):
                fields[key][:,b] = bits(values[index[:,None],sites])
            fields['residual'][:,b+1] = bits(x[index[:,None],sites])
            if not all(t.isfinite(a).all().item() for a in (*gua,x)):
                raise ArithmeticError(f'Nonfinite BF16 at block {b}')
            if b%8==7 or b==0:
                progress('white calibration forward',b+1,40,started,engine)

    final = x.detach().requires_grad_(True)
    z = engine.logits(final[:,-1]).float()
    first = z.detach().argmax(-1)
    expected = [row['original_first'] for row in rows]
    details = [{'case_id':row['case_id'],'first':f,'archived_first':e,'token_sites':row['token_sites']}
               for row,f,e in zip(rows,first.tolist(),expected)]
    if first.tolist()!=expected:
        return details, {'reason':'native first-token mismatch','layers':0}, None
    logp = z[index,first]-z.logsumexp(-1) if first_score is None else first_score(z,first)
    margin = z[:,palette['white']].logsumexp(-1)-z[:,palette['gray']].logsumexp(-1)
    derivative = [t.autograd.grad(logp.sum(),final,retain_graph=True)[0].cpu(),
                  t.autograd.grad(margin.sum(),final)[0].cpu()]
    fields['objectives'] = t.stack((logp,margin),dim=1).detach().cpu().numpy()
    del final,z,logp,margin
    for b in reversed(contract['blocks']):
        h = inputs.pop().cuda().requires_grad_(True)
        with engine.block(b) as layer:
            layer.requires_grad_(False)
            output, (_,_,a) = block(engine,layer,h,mask,position)
            if not np.array_equal(bits(a[index[:,None],sites]), fields['a'][:,b]):
                return details, {'reason':f'native replay drift in B{b}', 'layers':39-b}, None
            for objective in range(2):
                dx, da = t.autograd.grad(output,(h,a),grad_outputs=derivative[objective].cuda(),retain_graph=objective==0)
                if not (t.isfinite(dx).all().item() and t.isfinite(da).all().item()):
                    raise ArithmeticError(f'Nonfinite gradient in B{b}')
                derivative[objective] = dx.cpu()
                coords = index[:,None],sites
                fields['attribution'][:,objective,b] = (a[coords].detach().float()*da[coords].float()).cpu().numpy()
                if b==39:
                    with t.no_grad():
                        numerical = local_check(engine,layer,output,da,objective,first,palette)
                    for item, check in zip(details,numerical):
                        item.setdefault('finite_difference',[]).append(check)
        if b%8==0 or b==39:
            progress('white calibration reverse',40-b,40,started,engine)
    return details, {'layers':40}, fields


def worker():
    start = monotonic()
    print('White calibration 0/40 blocks. Starting bounded BF16.',flush=True)
    import torch

    sys.path.insert(0,str(SCRIPT.resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress

    permit = read(OUT/'run-permit.json')
    contract = read(PARENT/'frozen-contract.json')
    if digest(contract)!=permit['contract_sha256'] or file_sha(OUT/'questions.jsonl')!=permit['questions_sha256']:
        raise ValueError('Unregistered pilot inputs')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 unavailable')
    rows = lines(OUT/'questions.jsonl')
    with GpuLease():
        model = bounded_engine(Engine)()
        try:
            model.model.requires_grad_(False)
            details, stats, fields = capture(model,rows,contract,progress,start)
            save(OUT/'case_results.json', details)
            numerical = [v for row in details for v in row.get('finite_difference',[])]
            passed = fields is not None and len(numerical)==2*len(rows) and all(v['passed'] for v in numerical)
            if fields is not None:
                np.savez(OUT/'native-00.npz', ids=[row['case_id'] for row in rows], **fields)
            elapsed = monotonic()-start
            save(OUT/'conclusion.json', stats | {'passed':passed,'elapsed_seconds':round(elapsed,2),
                'prompts':len(rows),'finite_differences_passed':sum(v['passed'] for v in numerical),
                'finite_difference_total':len(numerical),'formal_projection_seconds':round(elapsed*24*1.2,2)})
        finally:
            model.close()


def execute():
    checked_dir(OUT, 2*2**30, operation='白色双归因技术校验')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    log = OUT/'worker.log'
    conclusion = OUT/'conclusion.json'
    if log.exists() and not conclusion.exists():
        raise ValueError('Previous attempt unresolved. Inspect before resuming without resetting the clock.')
    if not log.exists():
        with log.open('x',encoding='utf-8') as stream:
            try:
                result = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'worker'],
                     stdout=stream,stderr=subprocess.STDOUT,timeout=read(OUT/'run-permit.json')[STAGE],check=False).returncode
            except subprocess.TimeoutExpired:
                result = 'timeout'
        if not conclusion.is_file():
            save(conclusion,{'passed':False,'failure':result})
    if not (OUT/'case_results.json').is_file():
        save(OUT/'case_results.json',{'missing':'No complete standalone rows; see worker log.'})
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol',SCRIPT.name:'script','worker.log':'log'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','run-permit.json'),'reproducibility'))
    if (OUT/'native-00.npz').is_file() and read(conclusion).get('layers')==40:
        files['native-00.npz']='native_field'
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name,role in files.items()]})
    result = read(conclusion)
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(RUN,manifest,
        'completed' if result['passed'] else 'failed','白色开放校准逐题回放、数值归因复算与当前门状态。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(result,flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('worker','execute'))
    if parser.parse_args().stage=='worker':
        worker()
    else:
        execute()


if __name__=='__main__':
    main()
