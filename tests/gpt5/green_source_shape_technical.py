"""Calibrate native all-token, all-block backward replay on archived open questions."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from green_source_shape_preflight import OUT as PARENT, COPY, MDL
from colour_lab_missing_acquisition_audit import checked_dir, digest, file_sha, read, save
from colour_community_fixed_groups import parent_receipt
from c022_bounded_bf16_reader import bounded_engine
from deploy.test_archive_client import Client
from green_source_shape_preflight import CENTER, TOKEN_FILE, Center
from run_colour_lab_site_capture import assert_closed, readback
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.natural_register_runner import snapshot
from shared.dist_protocol.test_archive import validate_plan


OUT = PARENT.parent/'green_source_shape_technical_v1'
RUN = 'qwen14-green-source-shape-gradient-technical-v1'
METHOD = 'qwen14-green-source-shape-gradient-technical.v1'
SECONDS = 480
WIDTH = 208
BATCH = 8
APPROVAL = '我去睡觉了，请继续完成后续任务，并添加定时任务，自动完成授权，尽可能完成全部颜色的神经元群的分析， 如果完成了颜色的，可以继续完成  其他属性的神经元全的分析'
PLAN = '补采方案与预算-待审批.md'


def write_questions(path, rows):
    with path.open('w',encoding='utf-8',newline='\n') as stream:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=stream)


def prepare(archive):
    from transformers import AutoTokenizer

    lookup = archive.request(f'/runs?method={METHOD}&limit=1')
    if lookup['total']:
        raise ValueError('Technical stage already registered; reuse status')
    p = parent_receipt(archive,PARENT,('protocol.json','case_results.json','conclusion.json',PLAN))
    old = parent_receipt(archive,COPY,('discovery-B39.npz','case_results.jsonl'))
    if p['status']!='current_center_verified':
        raise ValueError('Preparation parent not currently verified')
    save(OUT/'centre-search.json',{'parent':p,'old_discovery':old,'method_query':lookup['total']})
    control = read(PARENT/'protocol.json')['acquisition']
    tok = AutoTokenizer.from_pretrained(MDL,local_files_only=True,trust_remote_code=False)
    if file_sha(MDL/'tokenizer.json')!=control['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer')
    if snapshot(MDL)!=control['model_snapshot']:
        raise ValueError('Wrong original BF16 weight snapshot')
    pairs = read(PARENT/'case_results.json')['opened_recall_copy_pairs']
    pick = [r for r in pairs if r['frame']==0 and r['card_position']=='early' and r['same_green_first_id']][:3]
    pick += [r for r in pairs if r['noun']=='crocodile' and r['frame']==0 and r['card_position']=='early']
    if len(pick)!=4:
        raise ValueError('Frozen four pairs are unavailable')
    ids = {i for pair in pick for i in pair['ids']}
    with (COPY/'case_results.jsonl').open(encoding='utf-8-sig') as stream:
        old_rows = [json.loads(line) for line in stream if '"cohort":"discovery"' in line]
    rows = []
    for r in old_rows:
        if r['case_id'] not in ids:
            continue
        tokens = tok.apply_chat_template([{'role':'user','content':r['input']}],tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_dict=False)
        if len(tokens)>WIDTH:
            raise ValueError('Original technical input exceeds original padded width')
        rows.append({'case_id':r['case_id'],'family_id':r['family_id'],'input_ids':tokens,'actual_first':r['first_token_id'],
                     'original_complete':r['output'],'scores':r['color_scores']})
    assert len(rows)==BATCH and {r['case_id'] for r in rows}==ids
    write_questions(OUT/'questions.jsonl',rows)
    choices = read(COPY/'protocol.json')['analysis']['selection']['choices']
    save(OUT/'color-choices.json',choices)
    sha = file_sha(OUT/'questions.jsonl')
    source = Path(__file__)
    code = file_sha(source)
    rule = {'phase':3688,'parent':p,'old_fields':old, 'authorization':APPROVAL,
            'phase3688_proposal_sha256':file_sha(PARENT/PLAN),'approved_seconds':{'technical':480,'behavior':720,'discovery':2400},
            'stage_seconds':SECONDS,'controls_sha256':file_sha(OUT/'color-choices.json'),'b39_native_exact':True,
            'vocab_margin_tolerance':.25,'finite_difference_max_abs':.20,'finite_difference_relative':.25,
            'gradient_objective':'m = logsumexp green logits minus logsumexp gray variants',
            'admission':'all eight old inputs reproduce raw G/U/A and actual first token; all 40 all-position VJPs finite; B39 one local FD per prompt agrees in sign and tolerance'}
    save(OUT/'run-permit.json',rule)
    plan = read(PARENT/'protocol.json')
    plan.update(title='同词 green · Qwen3-14B 原生全位置逐块梯度技术校准',
                objective='先在已开放旧题验收本地原生逐块反传能否用于颜色社区采集。',
                principle='按原批形状逐块重放，固定权重并以原值和数值差分检验。',
                hypothesis='完整 token 残差的原生反传可以在单卡分层读取和八分钟预算内复算。',
                alternatives='旧值、精度、注意力核、内存或输入身份不一致。',criteria=rule['admission'],
                entrypoint_sha256=code,execution_args=['worker'],
                dataset=plan['dataset']|{'id':'green-source-shape-technical-open-reuse','revision':'v1','case_count':8,
                        'content_sha256':sha,'questions_file_sha256':sha,'split_manifest_sha256':digest([r['case_id'] for r in rows]),
                        'exposure':'Exactly eight already measured open discovery prompts.'},
                acquisition=control|{'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':sha,
                        'inputs_sha256':digest([r['input_ids'] for r in rows]),'generation':{'steps':1,'batch':BATCH,'width':WIDTH,'thinking':False},
                        'capture':{'layers':list(range(40)),'readouts':['last input token'],'boundary':'B39 native G/U/A and all-layer matrix-free input gradients with full token causal masks'}},
                analysis={'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(rule),'selection':rule,
                        'required_artifact_roles':['questions','protocol','case_results','results','script','log','reproducibility']})
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    (OUT/source.name).write_bytes(source.read_bytes())
    check = archive.preflight(plan)
    save(OUT/'preflight.json',check)
    reg = archive.start(check,RUN,'recapture','已获批八分钟技术核验，按开放原题和已测原值校验新增反向梯度采集。',old['run_id'])
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registered technical plan differs')
    save(OUT/'registration.json',reg)


def block(engine,layer,x,mask,position):
    q,k,v = engine.qkv(layer,x,engine.rope(x,position))
    head = engine.attention(layer,q,k,v,mask).reshape_as(x)
    post = x+layer.self_attn.o_proj(head)
    h = layer.post_attention_layernorm(post)
    g,u = layer.mlp.gate_proj(h),layer.mlp.up_proj(h)
    a = layer.mlp.act_fn(g)*u
    return post+layer.mlp.down_proj(a),(g,u,a)


def local_finite_difference(t,engine,layer,x,dy,da,state,green,gray):
    a = state[2][:,-1]
    idx = da[:,-1].abs().argmax(-1)
    column = layer.mlp.down_proj.weight[:,idx].T.float()
    r = x[:,-1].float()
    norm = engine.decoder.norm
    head_weight = engine.model.lm_head.weight[green+gray].float()

    def local(value):
        hidden = norm.weight.float()*value*(value.square().mean(-1,keepdim=True)+norm.variance_epsilon).rsqrt()
        logits = hidden @ head_weight.T
        return logits[:,:len(green)].logsumexp(-1)-logits[:,len(green):].logsumexp(-1)

    del dy
    eps = .125
    slope = (local(r+column*eps)-local(r-column*eps))/(2*eps)
    grad = da[:,-1].gather(-1,idx[:,None]).float()[:,0]
    return [{'unit':int(i),'gradient':float(g),'fd_fp32_local':float(v),'activation':float(a[j,i])}
            for j,(i,g,v) in enumerate(zip(idx.tolist(),grad.tolist(),slope.tolist()))]


def worker():
    import torch as t

    start = time.monotonic()
    print('0/40 native blocks; starting BF16 open-case technical calibration.',flush=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress

    rows = [json.loads(line) for line in (OUT/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
    if not t.cuda.is_available() or not t.cuda.is_bf16_supported() or len(rows)!=BATCH:
        raise RuntimeError('Frozen single CUDA BF16 worker unavailable')
    raw_choices = read(OUT/'color-choices.json')
    green,gray = list(raw_choices[4]),list(raw_choices[3])
    with GpuLease():
        m = bounded_engine(Engine)()
        try:
            m.model.requires_grad_(False)
            pads = [WIDTH-len(r['input_ids']) for r in rows]
            ids = t.tensor([[m.tok.pad_token_id]*p+r['input_ids'] for p,r in zip(pads,rows)],device='cuda')
            valid = t.arange(WIDTH,device='cuda')[None]>=t.tensor(pads,device='cuda')[:,None]
            position = (valid.cumsum(-1)-1).masked_fill(~valid,0)
            mask = valid[:,None,None,:]&t.ones((WIDTH,WIDTH),device='cuda',dtype=t.bool).tril()
            inputs = []
            last_fields = None
            with t.no_grad():
                x = m.decoder.embed_tokens(ids)
                for b in range(40):
                    inputs.append(x.cpu())
                    with m.block(b) as layer:
                        x,fields = block(m,layer,x,mask,position)
                    if b==39:
                        last_fields = {key:v[:,-1].contiguous().view(t.uint16).cpu().numpy() for key,v in zip(('g','u','a'),fields)}
                    if not b or (b+1)%8==0:
                        progress('technical forward',b+1,40,start,m)
            result = x.detach().requires_grad_(True)
            logits = m.logits(result[:,-1]).float()
            margins = logits[:,green].logsumexp(-1)-logits[:,gray].logsumexp(-1)
            derivative = t.autograd.grad(margins.sum(),result)[0].cpu()
            expected_first = [r['actual_first'] for r in rows]
            first = logits.argmax(-1).tolist()
            offset = (margins.detach().cpu().numpy()-np.array([r['scores'][4]-r['scores'][3] for r in rows])).tolist()
            with np.load(COPY/'discovery-B39.npz',allow_pickle=False) as source:
                lookup = {s:i for i,s in enumerate(source['ids'].tolist())}
                take = [lookup[r['case_id']] for r in rows]
                exacts = {key:np.all(value==source[key][take],axis=1).tolist() for key,value in last_fields.items()}
            baseline_ok = first==expected_first and all(all(v) for v in exacts.values()) and max(map(abs,offset))<=.25
            stats = []
            finite = []
            details = [{'case_id':r['case_id'],'first':v,'archived_first':o,'margin_drift':d,
                        'gua_exact':{f:exacts[f][i] for f in exacts}} for i,(r,v,o,d) in enumerate(zip(rows,first,expected_first,offset))]
            save(OUT/'case_results.json',{'cases':details,'layers':stats,'local_finite_difference':finite})
            if baseline_ok:
                for b in range(39,-1,-1):
                    xx = inputs[b].cuda().requires_grad_(True)
                    with m.block(b) as layer:
                        layer.requires_grad_(False)
                        yy,ff = block(m,layer,xx,mask,position)
                        dx,da = t.autograd.grad(yy,(xx,ff[2]),grad_outputs=derivative.cuda())
                        stats.append({'block':b,'input_gradient_finite':bool(t.isfinite(dx).all()),
                                      'unit_gradient_finite':bool(t.isfinite(da).all()),
                                      'earlier_positions_gradient_norm':float(dx[:,:-1].float().norm()),
                                      'last_position_attribution_norm':float((ff[2][:,-1].detach().float()*da[:,-1].float()).norm())})
                        if b==39:
                            with t.no_grad():
                                finite = local_finite_difference(t,m,layer,yy,derivative,da,ff,green,gray)
                        derivative = dx.cpu()
                    if b in (39,32,24,16,8,0):
                        progress('technical backward',40-b,40,start,m)
                        save(OUT/'case_results.json',{'cases':details,'layers':stats,'local_finite_difference':finite})
            fd_ok = len(finite)==BATCH and all(r['gradient']*r['fd_fp32_local']>0 and
                abs(r['gradient']-r['fd_fp32_local'])<=max(.20,.25*abs(r['fd_fp32_local'])) for r in finite)
            passed = baseline_ok and fd_ok and len(stats)==40 and all(r['input_gradient_finite'] and r['unit_gradient_finite'] for r in stats)
            save(OUT/'conclusion.json',{'passed':passed,'baseline_passed':baseline_ok,'finite_difference_passed':fd_ok,
                'batches':1,'cases':len(rows),'layers_completed':len(stats),'first_matches':sum(a==b for a,b in zip(first,expected_first)),
                'native_group_value_matches':{g:sum(v) for g,v in exacts.items()},'max_margin_drift':max(map(abs,offset)),
                'worker_elapsed_seconds':round(time.monotonic()-start,2),'gpu_seconds_budget':SECONDS})
        finally:
            m.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('execute','worker'))
    if parser.parse_args().stage=='worker':
        worker()
        return
    import subprocess

    checked_dir(OUT,16*2**30,operation='颜色社区 BF16 梯度技术校准预算')
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if (OUT/'worker.log').exists() and not (OUT/'conclusion.json').exists():
        raise ValueError('Prior attempt has no conclusion; investigate it before using remaining budget')
    if not (OUT/'worker.log').exists():
        start = time.monotonic()
        with (OUT/'worker.log').open('w',encoding='utf-8') as stream:
            try:
                status = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__)),'worker'],
                    stdout=stream,stderr=subprocess.STDOUT,timeout=SECONDS,check=False).returncode
            except subprocess.TimeoutExpired:
                status = 'timeout'
        if not (OUT/'conclusion.json').is_file():
            save(OUT/'conclusion.json',{'passed':False,'worker_status':status,'worker_elapsed_seconds':round(time.monotonic()-start,2)})
        if not (OUT/'case_results.json').is_file():
            save(OUT/'case_results.json',{'missing':'worker stopped before readouts; see worker.log'})
    result = read(OUT/'conclusion.json')
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             Path(__file__).name:'script','worker.log':'log'}
    roles.update(dict.fromkeys(('centre-search.json','run-permit.json','color-choices.json','preflight.json','registration.json'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in roles.items()]})
    local = OUT/'server-receipt.json'
    receipt = read(local) if local.is_file() else archive.submit(RUN,manifest,'completed' if result['passed'] else 'failed',
            '完成旧原题技术核验和门判定。' if result['passed'] else '技术门失败或超时，保留原始日志和已采结果。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(result,flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
