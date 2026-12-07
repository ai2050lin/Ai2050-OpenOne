"""Replay five archived first-token reversals and matched stable objects at widths 24,25,24."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir,write_questions)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_batch_layout as previous

PARENT=previous.OUT
ATLAS=previous.ATLAS
OUT=PARENT.parent/'unaided_colour_width_aba_v1'
SCRIPT=HERE/'unaided_colour_width_aba.py'
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_unaided_width.cjs'
METHOD='unaided-colour-width-aba.v1'
WIDTHS=(24,25,24)
CAP=240
RULE=dict(question='Is changing only masked left-padding width sufficient to reproduce each of the five known 24/25 first-token switches with precisely fixed logical sequences, batch contents and row indices?',
    material='All five known flips, each matched to a distinct stable noun in both historical widths, identical frame, logical length and batch size 32. Break control ties by frozen SHA256 of index and control IDs. Prefer no repeated noun. Ten logical inputs in a 32-row fixed order repeated identically in all three conditions. Padding companions are copies; count each target once.',
    measures='Natural native BF16 CUDA, unrestricted first token only. Run widths 24,25,24 in that order per block with same valid-token position IDs and identical attention masks restricted to valid tokens. Capture all full-vocabulary logits for ten first lanes, B26/H36 and logical-source diagnostic attention; B36 and B39 native G/U/A, and all 40 block input, post-attention and block-output residuals at noun-end and answer. Save lossless XOR against the first arm. Locate earliest nonzero at observed sites and retain ties.',
    gates='First/last width-24 runs must exactly restore all recorded residuals, raw head, attention, G/U/A, colour scores and full-vocabulary logits for all 10. Each width must also reproduce each source-specific archived top1, 11 scores and B26/H36, attention and B36/B39 G/U/A, with bitwise equality of stored FP32 values. Scope-wide historical attribution requires all five flips reproduced at both widths, all five controls stable, and both numerical gates. If archival calibration fails report within-run contrasts separately. Tied top logits use native argmax and report tie count and exact competing logits.',
    scope='Technical replay on selected known cases only. No model intervention, new family, shape-control evidence, or general colour prediction. A change in a padded kernel configuration is not identifying the arithmetic operation responsible. 240 seconds maximum for single GPU worker inclusive of startup; no retries.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    matches={}
    for k,v in [('method',METHOD),('q','批宽'),('q','同题批形'),('q','固定布局'),('q','物理恢复')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={f.name:parent_receipt(cli,f,names) for f,names in [
        (PARENT,('case_results.jsonl','native.jsonl','questions.jsonl','protocol.json','conclusion.json')),
        (ATLAS,('test.py','protocol.json','questions.jsonl'))]}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print('Existing layouts and native measurement receipts verified.',flush=True)


def roster():
    cases=previous.lines(PARENT/'case_results.jsonl')
    source={q['case_id']:q for q in previous.lines(PARENT/'questions.jsonl')}
    def comparable(r):
        return {v['size'] for v in r['layout']}=={32} and {v['width'] for v in r['layout']}=={24,25}
    flips=sorted([r for r in cases if not r['first_equal']],key=lambda r:r['case_id'])
    assert len(flips)==5 and all(comparable(r) for r in flips)
    taken={r['noun'] for r in flips}
    controls=[]
    for flip in flips:
        candidates=[r for r in cases if r['first_equal'] and comparable(r) and r['noun'] not in taken
                    and r['frame']==flip['frame'] and r['layout'][0]['length']==flip['layout'][0]['length']]
        if not candidates:
            raise ValueError('No same-frame same-length stable control for '+flip['noun'])
        control=min(candidates,key=lambda r:digest([METHOD,flip['case_id'],r['case_id']]))
        taken.add(control['noun']);controls.append(control)
    qs=[]
    for j,r in enumerate(flips+controls):
        original=source[r['ids'][0]]
        assert len(original['input_ids'])<=24 and original['input_ids']==source[r['ids'][1]]['input_ids']
        qs.append(original|dict(role='flip' if j<5 else 'control',slot=j,match=flips[j%5]['case_id'],
            ref_by_width={str(l['width']):cid for cid,l in zip(r['ids'],r['layout'])},
            expected_by_width={str(l['width']):t for t,l in zip(r['first_ids'],r['layout'])}))
    return qs


def launch():
    assert not (OUT/'run-location.json').exists()
    proof=read(OUT/'centre-search.json');cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    assert proof['matches'][METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    qs=roster();write_questions(OUT/'questions.jsonl',qs)
    plan=read(ATLAS/'protocol.json');acq=plan['acquisition'];parent=plan['analysis']['selection']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    policy=dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,batch_slots=[q['case_id'] for q in qs]*3+[q['case_id'] for q in qs[:2]],
                widths=list(WIDTHS),units=parent['units'],choices=parent['choices'],colors=parent['colors'],
                dependencies={p.name:file_sha(p) for p in [SCRIPT,VIEW,QA,HERE/'real_object_color_atlas.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py']})
    assert file_sha(ATLAS/'test.py')==file_sha(HERE/'real_object_color_atlas.py')
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(SCRIPT)
    plan.update(title='无档案原题固定同行的 24、25、24 批宽与选词恢复',objective=RULE['question'],principle=RULE['measures'],
        criteria=RULE['gates'],hypothesis='A single extra masked left-padding column is sufficient to reproduce the five historical winner-ID reversals.',
        alternatives='Other batch companions, lane, machine state or kernel precision may matter. All other valid-token data and positions are fixed.',
        dataset=plan['dataset']|dict(id='unprompted-colour-physical-width-aba',revision='v1',case_count=len(qs),
            questions_file_sha256=sha,content_sha256=sha,split_manifest_sha256=digest([(q['case_id'],q['role']) for q in qs]),exposure=RULE['material']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['worker'],widths=list(WIDTHS),batch=32,greedy_steps=1),
            capture=dict(layers=list(range(40)),readouts=['noun end','answer'],boundary=RULE['measures'])),
        analysis=dict(method_version=METHOD,selection=policy,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_reason='历史批次伴随改变同行与批宽，缺单因素同题恢复，补三次布局的原始记录。',archive_source_run_id='',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def pack(path,**arrays):
    encoded={k:np.concatenate((a[:1],a[1:]^a[:1]),axis=0) for k,a in arrays.items()}
    np.savez_compressed(path,**encoded)


def unpack(path):
    with np.load(path,allow_pickle=False) as z:
        result={k:z[k] for k in z.files}
    for a in result.values():a[1:]^=a[:1]
    return result


def acquire(work,qs,policy):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    from real_object_color_atlas import logits_info
    start=monotonic();print(f'Width replay: loading BF16; 0/40 blocks, {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    units=policy['units'];count=len(qs);roster_by_id={q['case_id']:q for q in qs}
    packet=[roster_by_id[c] for c in policy['batch_slots']]
    assert len(packet)==32 and packet[:count]==qs
    bits=lambda x:x.detach().contiguous().view(t.uint16).cpu().numpy()
    # Checkpoints keep 2 sites and 3 residual boundaries for every block and unique row.
    field=np.empty((3,40,count,2,3,5120),np.uint16)
    blocks=[];raw=[{} for _ in WIDTHS];observed=[]
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for width in WIDTHS:
                ids=t.full((32,width),model.tok.pad_token_id,dtype=t.long,device='cuda')
                valid=t.zeros_like(ids,dtype=t.bool);places=[]
                for i,q in enumerate(packet):
                    seq=q['input_ids'];pad=width-len(seq)
                    assert pad>=0
                    ids[i,pad:]=t.tensor(seq,device='cuda');valid[i,pad:]=True
                    places.append([pad+q['span'][-1],width-1])
                pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                assert all(pos[i,valid[i]].tolist()==list(range(len(q['input_ids']))) for i,q in enumerate(packet))
                blocks.append(dict(x=model.decoder.embed_tokens(ids).cpu(),valid=valid,pos=pos,
                    mask=valid[:,None,None,:]&t.ones(width,width,device='cuda',dtype=t.bool).tril(),
                    sites=t.tensor(places[:count],device='cuda')))
            rows=t.arange(count,device='cuda')[:,None]
            for b in range(40):
                with model.block(b) as layer:
                    for idx,c in enumerate(blocks):
                        x=c['x'].cuda();q,k,v=model.qkv(layer,x,model.rope(x,c['pos']))
                        z=model.attention(layer,q,k,v,c['mask']).reshape_as(x)
                        post=x+layer.self_attn.o_proj(z)
                        if b==26:
                            h=36;qscores=q[:,h,-1:].float();keys=k[:,h//model.groups].float()
                            scores=(qscores@keys.transpose(-1,-2))*128**-.5
                            probs=scores.masked_fill(~c['valid'][:,None],-t.inf).softmax(-1)[:,0]
                            raw[idx]['head128']=bits(z[:count,-1,h*128:(h+1)*128])
                            raw[idx]['attention']=[probs[i,-len(r['input_ids']):].cpu().tolist() for i,r in enumerate(qs)]
                        pre=layer.post_attention_layernorm(post);g=layer.mlp.gate_proj(pre);u=layer.mlp.up_proj(pre)
                        a=layer.mlp.act_fn(g)*u
                        if str(b) in units:
                            raw[idx]['gua'+str(b)]=bits(t.stack([v[:count,-1,units[str(b)]] for v in (g,u,a)],-1))
                        y=post+layer.mlp.down_proj(a)
                        for k0,value in enumerate((x,post,y)):field[idx,b,:,:,k0]=bits(value[rows,c['sites']])
                        c['x']=y.cpu()
                if b==0 or (b+1)%5==0:progress('same 32 lanes, 24/25/24',b+1,40,start,model)
            for idx,c in enumerate(blocks):
                logits=model.logits(c['x'][:,-1].cuda())
                assert logits.dtype==t.bfloat16
                raw[idx]['logits']=bits(logits[:count])
                pooled=logits_info(logits,policy['choices']).cpu().tolist()
                ids=logits.argmax(-1).tolist()
                observed.append([dict(top=ids[i],word=model.tok.decode([ids[i]]),scores=pooled[i],attention=raw[idx]['attention'][i]) for i in range(count)])
        finally:
            model.close()
    save(work/'observed.json',observed)
    pack(work/'prediction-bits.npz',**{k:np.stack([v[k] for v in raw]) for k in ['logits','head128','gua36','gua39']})
    pack(work/'residual-bits.npz',field=field)
    print(f'Width replay complete in {monotonic()-start:.1f}s; all 30 observations retained.',flush=True)


def decode(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)


def analyze(work,qs,policy):
    observed=read(work/'observed.json');raw=unpack(work/'prediction-bits.npz')
    field=unpack(work/'residual-bits.npz')['field']
    archived={r['case_id']:r for r in previous.lines(PARENT/'native.jsonl')}
    results=[]
    for i,q in enumerate(qs):
        obs=[arm[i] for arm in observed];v=decode(raw['logits'][:,i])
        assert np.isfinite(v).all() and [r['top'] for r in obs]==v.argmax(axis=1).tolist()
        native={k:decode(raw[k][:,i]).tolist() for k in ('head128','gua36','gua39')}
        history=[]
        for j,width in enumerate(WIDTHS):
            ref=archived[q['ref_by_width'][str(width)]]
            assert ref['top']==q['expected_by_width'][str(width)]
            history.append(dict(top=obs[j]['top']==ref['top'],scores=obs[j]['scores']==ref['scores'],
                attention=ref['attention']==obs[j]['attention'],
                **{k:previous.same_bits(native[k][j],ref[k]) for k in native}))
        restore={k:np.array_equal(val[0,i],val[2,i]) for k,val in raw.items()}
        restore.update(residual=np.array_equal(field[0,:,i],field[2,:,i]),observation=obs[0]==obs[2])
        expected=[q['expected_by_width'][str(w)] for w in WIDTHS]
        pair=[expected[0],expected[1]]
        if pair[0]==pair[1]:
            sort=np.argsort(-v[0],kind='stable')
            pair[1]=int(next(t for t in sort if t!=pair[0]))
        competitors=v[:,pair]
        stats={}
        for s,name in enumerate(('noun','answer')):
            delta=decode(field[1,:,i,s])-decode(field[0,:,i,s])
            counts=(delta!=0).sum(-1)
            nz=np.argwhere(counts>0)
            stats[name]=dict(nonzero=counts.tolist(),L2=np.linalg.norm(delta,axis=-1).tolist(),
                             maximum=np.abs(delta).max(-1).tolist(),first=nz[0].tolist() if len(nz) else None)
        results.append(dict(case_id=q['case_id'],noun=q['noun'],role=q['role'],frame=q['frame'],slot=i,
            prompt=q['prompt'],input_ids=q['input_ids'],positions=[q['span'][-1],len(q['input_ids'])-1],observed=obs,
            expected=expected,history=history,restore=restore,historical_match=all(all(x.values()) for x in history),
            top_sequence_matches=expected==[r['top'] for r in obs],competitor_ids=pair,competitor_logits=competitors.tolist(),
            margins=(competitors[:,0]-competitors[:,1]).tolist(),ties_at_max=(v==v.max(-1,keepdims=True)).sum(-1).tolist(),
            field=stats,native=native))
    recovered=sum(all(r['restore'].values()) for r in results)
    old=sum(r['historical_match'] for r in results)
    flips=sum(r['top_sequence_matches'] for r in results if r['role']=='flip')
    controls=sum(r['top_sequence_matches'] for r in results if r['role']=='control')
    summary=dict(restored=recovered,archival_exact=old,flips_reproduced=flips,stable_controls=controls,
        cases=len(qs),passed=recovered==old==10 and flips==controls==5,
        tie_in_any_arm=[r['noun'] for r in results if max(r['ties_at_max'])>1],
        first_difference={s:dict(Counter(str(r['field'][s]['first']) for r in results)) for s in ('noun','answer')},
        causal_scope='Only physical padding width in this BF16 implementation; one native greedy step on ten previously known inputs.')
    write_questions(work/'case_results.jsonl',results);save(work/'conclusion.json',summary)
    lib=REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf-8').replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    payload=json.dumps(dict(records=results,units=policy['units']),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    (work/'width-3d.html').write_text(template.replace('__DATA__',payload),encoding='utf-8')
    return summary


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection']
    qs=previous.lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(p)==spec['dependencies'][p.name] for p in [VIEW,QA,HERE/'real_object_color_atlas.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py'])
    if sys.argv[1]=='acquire':
        acquire(work,qs,spec);return
    declared={}
    def keep(name,role):
        declared[name]=role
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in declared.items()]))
    for path in [OUT/'centre-search.json',VIEW,QA]:
        shutil.copyfile(path,work/path.name);keep(path.name,'reproducibility')
    start=monotonic()
    try:
        print('Starting single serial GPU worker with 240 s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        for name in ('residual-bits.npz','prediction-bits.npz','observed.json'):
            keep(name,'native_field')
        report=analyze(work,qs,spec);report['gpu_worker_wall_seconds']=round(elapsed,2)
        save(work/'conclusion.json',report);keep('width-3d.html','derived')
        subprocess.run(['node',str(QA),str(work)],timeout=90,check=True)
        keep('browser-check.json','reproducibility');print(report,flush=True)
    except Exception as e:
        fail=dict(stage='GPU or subsequent audit',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name in ('residual-bits.npz','prediction-bits.npz','observed.json'):
            if (work/name).is_file():keep(name,'native_field')
        if not (work/'case_results.jsonl').exists():write_questions(work/'case_results.jsonl',[fail])
        prior=read(work/'conclusion.json') if (work/'conclusion.json').exists() else {}
        save(work/'conclusion.json',prior|dict(technical_failure=fail))
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    readback(center,OUT,loc['run_id'],receipt)
    for n in ('conclusion.json','browser-check.json','width-3d.html'):
        if (work/n).is_file() and not (OUT/n).exists():os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker()
    else:
        checked_dir(OUT,256*2**20,operation='无档案原题填充宽度重放')
        sys.exit({'search':search,'launch':launch,'readback':read_back}[sys.argv[1]]())
