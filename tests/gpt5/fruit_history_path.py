"""Discovery-only native head-source probabilities and B39 gradient scores, on registered Qwen trials."""
from collections import defaultdict
from functools import partial
from pathlib import Path
import os
import shutil
import sys
import time
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import fruit_history_qwen as Q
from fruit_history_sources import OUT,read
from fruit_history_match import rows
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from long_color_binding import progress

D=OUT/'native-discovery'
ENTRY=ROOT/'tests/gpt5/fruit_history_path.py'
METHOD='cgn-two-row-native-source-screen.v1'
ROLES=('value','id','newline')
RULE=dict(screen='Require the prespecified discovery AND independent confirm behavioural gates. Discovery linked prompts only, both requests and both row orders in both wordings. On each of all 40 layers and all 40 query heads at the last prompt position, measure attention mass on the requested vs distractor value token(s), ID token(s) or the immediate post-value newline token. Source-head score is minimum of four mean paired selectivity contrasts across wording and order. Freeze the single best head and source region if weakest-cell advantage exceeds .05. All cells and losers saved. QK evidence is observational; discovery retains scalar group probabilities across every head, not full Q/K/V tensors.',
    neurons='Native B39 A times analytic gradient of logsumexp(own colour token variants) minus logsumexp(other row colour variants), including final RMSNorm derivative. Group of eight highest units by minimum mean signed attribution across wording/order cells. Record the full 17408 scores for every discovery prompt. Positive scores predict that removing the group should reduce the own-minus-other logit margin; need independent matched interventions.',
    crosscheck='Replay the same frozen inputs, batch size, width and BF16 continuous tensor layout. Last-position native BF16 G/U/A, post-attention and terminal residual and first-token prediction must reproduce the behavioural run exactly on every prompt before promoting the candidate. This is an intra-machine provenance check. On mismatch retain outputs and withhold confirmation. Reserve is unopened here.')

def versions():
    return Q.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}

def freeze(w,token):
    checked_dir(D,2*2**30,operation='行为过门后冻结发现用来源对照')
    p=read(w/'protocol.json');summary=read(w/'conclusion.json')
    assert summary['state']=='completed' and all(summary['gates'][k]['passed'] for k in ('discovery','confirm'))
    client=Client(token_file=token)
    ack=client.request('/runs/'+summary['run']+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
    checks=[]
    for k,term in [('method',METHOD),('q','两行'),('q','选源'),('q','注意力来源')]:
        hit=client.request('/runs?'+urlencode({k:term,'limit':30}));checks.append(dict(term=term,n=hit['total'],matches=[r['id'] for r in hit['items']]))
    assert checks[0]['n']==0
    raw={r['name']:r['sha256'] for r in ack['artifacts']}
    for n in ('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'):assert raw[n]==file_sha(w/n)
    save(D/'history.json',dict(queries=checks,parent=summary['run'],receipt=ack['receipt_sha256'],work=w.name,objects=raw))
    qs=[q for q in rows(w/'questions.jsonl') if q['stage']=='discovery' and q['arm']=='linked']
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');v=versions()
    s=dict(rules=RULE,versions=v,width=p['analysis']['selection']['width'],batch=8,choices=p['analysis']['selection']['choices'],parent_history=file_sha(D/'history.json'))
    plan=p|dict(title='真实品种历史读取：全层逐头来源选择和末层单元发现',objective='冻结能在两种句式和两种行序中区分正确来源的 Head 和 B39 单元，预测独立品系上的阻断方向。',principle=RULE['screen'],criteria=RULE['crosscheck'],hypothesis='能选对历史的原题有跨序列位置的共同来源读写。',alternatives='最后位置可能从公共后缀而非直接从两行取源；下游作用可能分布在多个头或残差旁路。',entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=p['dataset']|dict(id='cgn-discovery-native-source-selection',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure='Already measured discovery items only; no reserve outcomes.'),
        acquisition=p['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy_steps=1,width=s['width'],batch=8),capture=dict(layers=list(range(40)),readouts=['final query','both named rows'],boundary='Native attention probabilities summed over three source region pairs and B39 native G/U/A, signed gradient scores and residual.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(plan);save(D/'plan.json',plan);print('Frozen discovery',len(qs),digest(plan))

def batches(m,qs,width):
    t=m.t;chunks=[]
    assert len(qs)%8==0
    for i in range(0,len(qs),8):
        batch=qs[i:i+8];ids=t.full((8,width),m.tok.pad_token_id,dtype=t.long,device='cuda');valid=t.zeros_like(ids,dtype=t.bool)
        region=np.zeros((8,len(ROLES),2,width),bool)
        for j,q in enumerate(batch):
            n=len(q['input_ids']);pad=width-n;ids[j,pad:]=t.tensor(q['input_ids'],device='cuda');valid[j,pad:]=True
            for side,number in enumerate((q['member'],1-q['member'])):
                v=q['spans']['value'+str(number)]
                nxt=max(v)+1
                assert m.tok.decode([q['input_ids'][nxt]]).startswith('\n')
                for role,idx in enumerate((v,q['spans']['id'+str(number)],[nxt])):
                    region[j,role,side,np.array(idx)+pad]=True
        chunks.append(dict(rows=batch,x=m.decoder.embed_tokens(ids).cpu(),valid=valid,region=t.tensor(region,device='cuda')))
    return chunks

def unit_attribution(m,l,a,y,qs,choices):
    t=m.t;indices=sorted(set(sum(choices,[])));weight=m.model.lm_head.weight[indices].float();gamma=m.decoder.norm.weight.float()
    inv=(y.float().square().mean(-1,keepdim=True)+m.decoder.norm.variance_epsilon).rsqrt()
    logits=(y.float()*inv*gamma)@weight.T;directions=[]
    for j,q in enumerate(qs):
        def direction(color):
            ix=[indices.index(v) for v in choices[COLORS.index(color)]]
            return logits[j,ix].softmax(0)@weight[ix]
        directions.append((direction(q['own'])-direction(q['other']))*gamma)
    d=t.stack(directions);grad=inv*(d-y.float()*(d*y.float()).mean(-1,keepdim=True)*inv.square())
    return (grad@l.mlp.down_proj.weight.float())*a.float()

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp)
    assert digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and s['versions']==versions()
    h=read(D/'history.json');assert file_sha(D/'history.json')==s['parent_history']
    parent=OUT.parent/'routine-work'/h['work'];w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='真实品系来源头与单元全场')
    rid=read(qp.parent/'review.json')['server_run_id'];Q.P.checked_model_snapshot()
    mass=np.zeros((len(qs),40,40,len(ROLES),2),dtype=np.float32);native=defaultdict(list);attrs=[];tops=[]
    old={r['case_id']:r for r in rows(parent/'case_results.jsonl')};look={}
    for path in sorted(parent.glob('discovery-*-B39.npz')):
        assert h['objects'][path.name]==file_sha(path)
        with np.load(path,allow_pickle=False) as z:
            data={n:z[n] for n in ('g','u','a','post','y')}
            for i,k in enumerate(z['ids']):look[str(k)]={n:a[i] for n,a in data.items()}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine();t=m.t
        try:
            chunks=batches(m,qs,s['width']);triangle=t.ones(s['width'],s['width'],device='cuda',dtype=t.bool).tril();start=time.monotonic()
            for b in range(40):
                with m.block(b) as l:
                    for i,c in enumerate(chunks):
                        x=c['x'].cuda();v=c['valid'];pos=(v.cumsum(-1)-1).masked_fill(~v,0);q,k,val=m.qkv(l,x,m.rope(x,pos));weights=m.read(q[:,:,-1:],k,v[:,None,None,:])
                        mass[i*8:i*8+8,b]=t.einsum('bht,brst->bhrs',weights,c['region'].float()).cpu().numpy()
                        att=m.attention(l,q,k,val,triangle&v[:,None,None,:]).reshape_as(x)
                        post=x+l.self_attn.o_proj(att);nh=l.post_attention_layernorm(post);g=l.mlp.gate_proj(nh);u=l.mlp.up_proj(nh);a=l.mlp.act_fn(g)*u;y=post+l.mlp.down_proj(a)
                        c['x']=y.cpu()
                        if b==39:
                            for n,raw in [('g',g),('u',u),('a',a),('post',post),('y',y)]:native[n].append(raw[:,-1].contiguous().view(t.uint16).cpu().numpy())
                            attrs.append(unit_attribution(m,l,a[:,-1],y[:,-1],c['rows'],s['choices']).cpu().numpy())
                            tops.extend(m.logits(y[:,-1]).argmax(-1).tolist())
                if not b or (b+1)%5==0:progress('Discovery: native source and B39 attribution',b+1,40,start,m)
        finally:m.close()
    native={n:np.concatenate(v) for n,v in native.items()};attr=np.concatenate(attrs);ids=[q['case_id'] for q in qs]
    np.savez_compressed(w/'discovery-native.npz',ids=ids,mass=mass,attr=attr,**native)
    cells=[];ucells=[]
    for frame in range(2):
        for order in range(2):
            i=[i for i,q in enumerate(qs) if q['frame']==frame and q['order']==order]
            cells.append((mass[i,:,:,:,0]-mass[i,:,:,:,1]).mean(0));ucells.append(attr[i].mean(0))
    score=np.min(cells,0);b,head,role=map(int,np.unravel_index(score.argmax(),score.shape))
    ins=np.min(ucells,0);units=list(map(int,np.argsort(-ins,kind='stable')[:8]))
    cases=[]
    for i,q in enumerate(qs):
        k=ids[i];same={n:bool(np.array_equal(raw[i],look[k][n])) for n,raw in native.items()}
        cases.append(dict(case_id=k,input=q['prompt'],actual=q['actual'],own=q['own'],output=old[k]['output'],top=tops[i],old_top=old[k]['first_token_id'],native_equal=same,source_masses=mass[i,b,head,role].tolist(),attribute=attr[i,units].tolist()))
    exact=sum(all(r['native_equal'].values()) and r['top']==r['old_top'] for r in cases)
    candidate=dict(block=b,head=head,region=ROLES[role],weakest=float(score[b,head,role]),cells=[float(cell[b,head,role]) for cell in cells],units=units,attributions=ins[units].tolist())
    conclusion=dict(run=rid,state='completed',n=len(qs),reproduced=exact,candidate=candidate,passed=bool(exact==len(qs) and candidate['weakest']>.05 and min(candidate['attributions'])>0),width=s['width'],parent=h['parent'])
    write_lines(w/'case_results.jsonl',cases);save(w/'conclusion.json',conclusion);shutil.copyfile(D/'history.json',w/'history.json')
    with ZipFile(w/'source.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in [('source.zip','reproducibility'),('history.json','reproducibility'),('discovery-native.npz','native_field')]]))
    print('Frozen discovery candidate',candidate,'exact',exact,'/',len(qs),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(Path(sys.argv[2]),sys.argv[3])
    else:collect()
