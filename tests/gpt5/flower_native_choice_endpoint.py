"""Replay both B39 boundaries with the original BF16 full vocabulary and account for unit writes."""
from collections import Counter
from functools import partial
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
import shutil
import sys
import time
import numpy as np
from name_choice_crossfit import WORK,OUT as PRIOR,PARENT,ROOT,RESULT,read,rows,save,write_lines,file_sha,digest,COLORS,UNITS,Client,checked_dir,validate_plan
from fresh_suffix_pairs import B,P
from deploy.test_archive_client import runtime_identity

OUT=RESULT/'flower_native_endpoint_v1';ENTRY=Path(__file__).resolve()
METHOD='flower-b39-native-vocabulary-endpoints.v1'
WHY='在同一批真实学名题上，首次精确重放末层前后全词表，区分实际色词改选、拼写、色组聚合与舍入，再逐单元分账实际竞争词。'
RULE=dict(material='Exactly the 196 already exposed discovery prompts from the 49 original genus pairs. Preserve the independently closed 192 confirmation prompts. Read-only, local native BF16 endpoint modules, CUDA single RTX 5080, original model and tokenizer, 8 rows and 80 tokens for down-projection and 8-row full-vocab readout. Replay only existing final prompt position, no upstream transformer forward, no new generation, no editing weights. Retain both native full-vocabulary BF16 vectors and signed FP32 unit terms indexed by case and token.',
    gate='Prior to interpretation: all 196 final unrestricted first-token IDs exact, all archived colour-group logits maximum absolute difference <=1e-6, native G/U multiplication bit-exact and reconstructed final residual bit-exact at every dimension using the 8x80 native down projection. Report every numerical failure. If any fail, withhold aggregate mechanism conclusions; keep the raw audit. No behavioural gate or blind families reopened. At most 500 MiB added, including temporary matrices on disk; run in batches with progress and a GPU lease.',
    outcome='Use native argmax over entire vocabulary (lowest index for ties); report ties and positive margins at each endpoint. Decode single token trimmed/casefolded, grey->gray. Record exact ID change, same basic colour with different token, different basic colours, and transitions involving another token. Report native pooled 11-colour mode independently of first token and of archived complete answer. Track all 10 previous FP32 pre-lens disagreements and all 3 final pooled-precision disagreements including their overlap. Stratify by previous frozen FP32 margin <1 vs >=1. No inference that the pre-MLP readout was a separate generated answer.',
    ledger='For a changed token let n=actual final full-vocab winner, o=initial native winner; for unchanged use n=winner, o=highest other initial token, earliest ID for ties. With q=(Wn-Wo)*gamma and r_x,r_y epsilon-corrected RMS, sum native SiLU(G_i)*U_i times Wdown_i.q/r_y across ALL 17408 units. Track separate input rescaling q.x*(1/r_y-1/r_x), residual/down BF16 roundoff, and final vs initial normalization/unembed rounding. Use FP64 for the ideal scalar projections, require closure at 1e-4 logit per item and |unit sum - measured residual-write projection|<=0.20 to interpret concentration on that item. Account for native before/after margins even when tied.',
    concentration='Predeclare K50 and K90 of total POSITIVE signed write mass, top-eight share of positive mass, sum of signed/absolute/negative writes and previous eight candidate contributions. These are retrospective per-case upper-ranked units, with different competitors on different cases. Only strict uniquely decided changed basic colour pairs with closed ledger in both wordings and >=8 distinct genus pairs per wording admit a descriptive group verdict: median K50 <=8 both wordings concentrated, >=32 both wordings dispersed, otherwise unresolved. No statistical power for causal effects, no perturbation or independent confirmations. Include unchanged, exact ties and wrong outputs separately.',
    examples='Return every identification, decoded competing token, all outcome flags, logits for original colour spellings, original full output, original physical flower colour and the two prior discrepancy flags. Preserve cases of ties or unsupported attributes. Separation between mathematical write accounting and necessary intervention.')


def freeze(token):
    checked_dir(OUT,500*2**20,operation='花色末层全词表原生端点复算')
    cl=Client(token_file=token);hits=[]
    for k,q in [('method',METHOD),('q','末层写入'),('q','末层原值'),('q','全词表'),('q','红蓝'),('q','绿灰'),('q','提取液'),('q','属名')]:
        data=cl.request('/runs?'+urlencode({k:q,'limit':25}))
        hits.append(dict(query=q,n=data['total'],matches=[{k:r.get(k) for k in ('id','title','reason')} for r in data['items']]))
    if hits[0]['n']:raise ValueError('existing method; consult archive before running')
    hashes={};parents={}
    for tag,d,w,names in [('native',PARENT,WORK,['protocol.json','case_results.jsonl','reproducibility.json',*[f'discovery-{i}-B39.npz' for i in (0,96,192)]]),
            ('predictions',PRIOR,PRIOR,['questions.jsonl','case_results.jsonl','protocol.json','conclusion.json','validation.json'])]:
        local=read(d/'closeout.json');ack=cl.request('/runs/'+local['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==local['receipt']
        all_files={a['name']:a['sha256'] for a in ack['artifacts']};hashes[tag]={n:all_files[n] for n in names}
        assert all(file_sha(w/n)==h for n,h in hashes[tag].items())
        parents[tag]=dict(run=local['run'],receipt=local['receipt'])
    save(OUT/'history.json',dict(hits=hits,parents=parents,hashes=hashes,new_validation=WHY))
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    qs=rows(OUT/'questions.jsonl');assert len(qs)==196 and all(q['stage']=='discovery' for q in qs)
    old=read(PRIOR/'protocol.json');code=file_sha(ENTRY)
    p=old|dict(title='末层 MLP 前后真的换了首词吗？全词表原生复核与实际竞争词的写入分账',objective=WHY,principle=RULE['ledger'],hypothesis='十一色近似读出的十个分歧只有一部分属于原模型严格改变基本色词。',alternatives='BF16 平分、同色异拼、聚合多个拼写或选择了基本色词以外的词。',
        criteria=RULE['gate']+' '+RULE['concentration'],entrypoint_sha256=code,execution_args=['analyse'],
        dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=dict(rule=RULE,history=file_sha(OUT/'history.json'),units=UNITS,dependencies={n:file_sha(ENTRY.with_name(n)) for n in ('fresh_suffix_pairs.py','name_choice_crossfit.py')}),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);pf=cl.preflight(p);save(OUT/'preflight.json',pf)
    src=parents['native']['run']
    assert any(m['run_id']==src and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    reg=cl.start(pf,'flower-native-end-'+digest(p)[:18],'analysis_only',WHY,src)
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'],flush=True)


def normalized(s):
    s=s.strip().casefold()
    return 'gray' if s=='grey' else s


def native_batch(m,layer,arrays,ix,width,choices):
    t=m.t;length=len(ix);indices=np.pad(ix,(0,8-length),mode='edge')
    def bf(k):return t.from_numpy(arrays[k][indices]).view(t.bfloat16).cuda()
    x,y,a=bf('post'),bf('y'),bf('a')
    full=t.zeros((8,width,a.shape[-1]),device='cuda',dtype=t.bfloat16);full[:,-1]=a
    replay=x+layer.mlp.down_proj(full)[:,-1]
    a_ok=(layer.mlp.act_fn(bf('g'))*bf('u')==a).all(-1)
    logits=[m.logits(h) for h in (x,y)]
    first=[l.argmax(-1) for l in logits]
    runner=[];tied=[]
    for l,top in zip(logits,first):
        mx=l.gather(1,top[:,None]);tied.append((l==mx).sum(1))
        masked=l.clone();masked.scatter_(1,top[:,None],-t.inf);runner.append(masked.argmax(-1))
    winner=first[1];other=t.where(first[0]!=winner,first[0],runner[0]);linear=m.model.lm_head.weight
    gamma=m.decoder.norm.weight.double()
    q=(linear[winner].double()-linear[other].double())*gamma
    eps=m.decoder.norm.variance_epsilon
    xd,yd=x.double(),y.double()
    rx=(xd.square().mean(1)+eps).sqrt();ry=(yd.square().mean(1)+eps).sqrt()
    dots_x=(q*xd).sum(1);dots_y=(q*yd).sum(1)
    init,final=dots_x/rx,dots_y/ry;rescale=dots_x/ry-init
    update=((yd-xd)*(q/ry[:,None])).sum(1)
    # Fix the contrast at the two observed IDs, with one final RMS scale for every column.
    unit=(a.double()*((q/ry[:,None])@layer.mlp.down_proj.weight.double())).float()
    total=unit.double().sum(1);residual_round=update-total
    margins=[(l.gather(1,winner[:,None]).float()-l.gather(1,other[:,None]).float()).flatten().double() for l in logits]
    readout_round=(margins[1]-final)-(margins[0]-init)
    closure=margins[1]-margins[0]-total-rescale-residual_round-readout_round
    def cpu(v):return v[:length].detach().cpu().numpy()
    all_logits=[cpu(l.contiguous().view(t.uint16)) for l in logits]
    diagnostics={k:cpu(v) for k,v in dict(a_ok=a_ok,y_ok=(replay==y).all(-1),first=first[0],last=winner,
        runner_before=runner[0],runner_after=runner[1],other=other,ties_before=tied[0],ties_after=tied[1],rms_before=rx,rms_after=ry,
        before=margins[0],after=margins[1],rescale=rescale,actual_write=update,unit_sum=total,residual_round=residual_round,
        readout_round=readout_round,closure=closure,all_units=unit).items()}
    pooled=[cpu(B.logits_info(l,choices)) for l in logits]
    return all_logits,pooled,diagnostics


def concentration(u):
    rank=np.argsort(-u,kind='stable');pos=np.maximum(0,u[rank].astype(float));c=np.cumsum(pos)
    if c[-1]==0:return dict(positive=0.,negative=float(u.sum(dtype=float)),k50=None,k90=None,top8_share=None,top8=[])
    return dict(positive=float(c[-1]),negative=float(np.minimum(0,u).sum(dtype=float)),
        k50=int(1+np.searchsorted(c,.5*c[-1])),k90=int(1+np.searchsorted(c,.9*c[-1])),
        top8_share=float(c[7]/c[-1]),top8=rank[:8].tolist())


def perform():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    from shared.dist_protocol.mechanism_trace import GpuLease
    plan=read(OUT/'protocol.json');h=read(OUT/'history.json');register=read(OUT/'registration.json')
    assert register['state']=='running' and plan['entrypoint_sha256']==file_sha(ENTRY) and file_sha(OUT/'history.json')==plan['analysis']['selection']['history']
    assert all(file_sha(ENTRY.with_name(n))==v for n,v in plan['analysis']['selection']['dependencies'].items())
    assert all(file_sha(w/n)==v for tag,w in [('native',WORK),('predictions',PRIOR)] for n,v in h['hashes'][tag].items())
    settings=read(WORK/'protocol.json')['analysis']['selection'];assert settings['batch']==8 and settings['width']==80
    qs=rows(OUT/'questions.jsonl');n=len(qs);by={r['case_id']:r for r in rows(WORK/'case_results.jsonl') if r['stage']=='discovery'}
    old={r['case_id']:r for r in rows(PRIOR/'case_results.jsonl')};ids=[q['case_id'] for q in qs]
    assert set(ids)==by.keys()==old.keys() and n==196
    checked_dir(OUT,500*2**20,operation='真实 BF16 端点和逐单元分账');print('Validating frozen weights before endpoint replay.',flush=True)
    P.checked_model_snapshot();start=time.monotonic();recs=[];units=[];art=[];choices=settings['choices']
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            with m.block(39) as layer:
                for offset in (0,96,192):
                    with np.load(WORK/f'discovery-{offset}-B39.npz',allow_pickle=False) as f:
                        names=f['ids'].tolist();assert names==ids[offset:offset+len(names)]
                        arrays={k:f[k] for k in ('a','g','u','post','y')}
                    for j in range(0,len(names),8):
                        ix=np.arange(j,min(j+8,len(names)))
                        logits,pool,batch=native_batch(m,layer,arrays,ix,settings['width'],choices)
                        part=f'full-vocabulary-{offset+j:03}.npz'
                        np.savez_compressed(OUT/part,ids=names[j:j+len(ix)],before=logits[0],after=logits[1]);art.append(part)
                        for li,index in enumerate(ix):
                            key=names[index];q=qs[offset+index];base=by[key];forecast=old[key]
                            info={k:v[li].item() for k,v in batch.items() if k!='all_units'};u=batch['all_units'][li];units.append(u)
                            w=[m.tok.decode([info[k]],skip_special_tokens=False) for k in ('first','last','other')];c=[normalized(word) for word in w]
                            if info['first']==info['last']:category='unchanged'
                            elif c[0] in COLORS and c[1] in COLORS:category='same_colour_spelling' if c[0]==c[1] else 'different_colour'
                            else:category='other_token'
                            err=float(np.abs(pool[1][li].astype(float)-base['color_scores']).max())
                            groups=[COLORS[p[li].argmax()] for p in pool]
                            info.update(token_ok=info['last']==base['first_token_id'],group_error=err,group_ok=err<=1.e-6)
                            strict=info['ties_before']==info['ties_after']==1
                            out=dict(case_id=key,family=q['family_id'],name=q['noun'],frame=q['frame'],reference=q['expected'],output=base['output'],
                                generated_ids=base['generated_ids'],eos=base['eos'],word=base['word'],token_text=w,category=category,unique_endpoints=strict,
                                source_batch=part,row=li,colour_scores=[p[li].tolist() for p in pool],native_modes=groups,
                                old_fp_pre=forecast['predictions']['lens'],old_fp_final=forecast['final_qa_colour'],
                                old_pre_miss=forecast['predictions']['lens']!=base['word'],
                                old_final_disagreement=forecast['final_qa_colour']!=forecast['archived_pooled_colour'],old_pre_margin=forecast['pre_mlp_margin'],
                                group_switch=groups[0]!=groups[1],ledger_pass=abs(info['closure'])<=1.e-4 and abs(info['residual_round'])<=.20,
                                old_eight_sum=float(u[UNITS].sum(dtype=float)),**info,**concentration(u))
                            recs.append(out)
                        write_lines(OUT/'case_results.jsonl',recs)
                        if len(recs)%32==0 or len(recs)==n:progress('native endpoints plus signed B39 writes',len(recs),n,start,m)
        finally:m.close()
    np.savez_compressed(OUT/'all-unit-writes.npz',ids=ids,indices=np.arange(len(units[0])),values=np.stack(units))
    audit=all(r['a_ok'] and r['y_ok'] and r['token_ok'] and r['group_ok'] for r in recs)
    groups=[]
    for fr in (0,1):
        good=[r for r in recs if r['frame']==fr and r['category']=='different_colour' and r['unique_endpoints'] and r['ledger_pass']]
        groups.append(dict(frame=fr,eligible=len(good),families=len({r['family'] for r in good}),median_k50=float(np.median([r['k50'] for r in good])) if good else None))
    verdict='underpowered'
    if audit and all(g['families']>=8 for g in groups):
        verdict='concentrated' if max(g['median_k50'] for g in groups)<=8 else 'dispersed' if min(g['median_k50'] for g in groups)>=32 else 'mixed'
    if not audit:verdict='numerical gate failed'
    def stats(rs):
        return dict(n=len(rs),categories=dict(Counter(r['category'] for r in rs)),
            different_unique=sum(r['category']=='different_colour' and r['unique_endpoints'] for r in rs),
            group_switch=sum(r['group_switch'] for r in rs),ties_before=sum(r['ties_before']>1 for r in rs),ties_after=sum(r['ties_after']>1 for r in rs),
            before_word=sum(normalized(r['token_text'][0])==r['word'] for r in rs),native_group_matches=sum(r['native_modes'][0]==r['word'] for r in rs))
    doc=dict(run=register['id'],state='completed',n=n,audit=audit,files=art,groups=groups,concentration=verdict,
        ledger_valid=sum(r['ledger_pass'] for r in recs),all=stats(recs),old_misses=stats([r for r in recs if r['old_pre_miss']]),
        precision=stats([r for r in recs if r['old_final_disagreement']]),overlap=sum(r['old_final_disagreement'] and r['old_pre_miss'] for r in recs),
        strong=stats([r for r in recs if r['old_pre_margin']>=1]),weak=stats([r for r in recs if r['old_pre_margin']<1]),
        checks={k:sum(r[k] for r in recs) for k in ('a_ok','y_ok','token_ok','group_ok')},
        max_group_error=max(r['group_error'] for r in recs),max_unit_round=max(abs(r['residual_round']) for r in recs),
        max_closure=max(abs(r['closure']) for r in recs))
    save(OUT/'conclusion.json',doc);rp=read(PRIOR/'reproducibility.json')
    save(OUT/'reproducibility.json',dict(provenance=rp['provenance'],runtime=runtime_identity(),code_sha=file_sha(ENTRY),
        input_sources=h['parents'],input_sha=h['hashes'],device=torch.cuda.get_device_name(),new_generation=False,
        new_upstream_forward=False,endpoint_forward=True,batch_size=8,down_width=80))
    print('Native gate',audit,doc['checks'],'counts',doc['all'],groups,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':perform()
