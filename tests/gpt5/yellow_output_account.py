"""Account for the actual emitted yellow token's logit margin at the last native MLP."""
import argparse
from base64 import b64encode
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlencode
from zipfile import ZipFile
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=ROOT/'tests/gpt5';sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(ROOT)]
import paired_colour_transfer as transfer
from paired_colour_transfer import parent,last,Client,Center,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,checked_dir,validate_plan,parent_receipt,write_questions
from c022_bounded_bf16_reader import bf16_range

OUT=parent.OUT.parent/'yellow_output_account_v1'
METHOD='yellow-output-account.v1'
SCRIPT=HERE/'yellow_output_account.py'
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_yellow_output_account.cjs'
CAP=120
FULL=parent.OUT.parent/'routine-work/run-zpmacpl_'
CODE=(SCRIPT,VIEW,QA,parent.SCRIPT,transfer.SCRIPT,HERE/'real_object_color_native.py',HERE/'real_object_color_atlas.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py')
RULE=dict(question='For the five fixed everyday objects whose model consistently says yellow while the proposed probe missed yellow, what contributes directly to the actual yellow token margin at the very last block?',
    material='Use only the two original exposed CoDa Single non-option prompts for banana, bee, canary, corn and lemon identified by Phase 3750. Verify all original actual first tokens are yellow and every strictly paired classifier missed them. Preserve original batch membership, width 64 and batch 12; measure only missing native last-block boundaries and colour-token logits. No new-family, intervention or discovery claim.',
    competitor='Actual archived top vocabulary ID as target. At native output choose highest INDIVIDUAL token logit among every frozen variant of the ten OTHER basic colours, lowest ID on ties. Retain ties and all colour logits. This is distinct from logsumexp colour scores, and from full-vocabulary runner-up.',
    budget='Zero parameter changes. If verified compatible inputs already contain the full boundaries use them. For remaining missing boundaries one serial native Qwen3-14B BF16 replay, 120 wall seconds cap. Stop if any original top ID, any pooled eleven colour score, or final full B39 A vector disagrees with the parent. Retain failures without altering cutoffs.',
    account='At actual last position capture incoming post-attention residual p before final MLP, BF16 down projection z, final residual y, and actual final normalized vector n. With frozen final RMS and target-minus-competitor unembedding w, take d = w * final norm weight / sqrt(mean(y^2)+eps). Each original B39 intermediate A_i contributes A_i*(Wdown[:,i] dot d). Report incoming dot(p,d), four specified B39 units jointly and individually, other 17404, native projection/add/RMS/output-logit rounding separately, full per-unit vector and weight/boundary IDs. Do not assign p to B36 or claim intervention. Use weights of exactly the archived snapshot.',
    gate='All ten original identities exact; FP64 accounting sum with separated rounding within 1e-5 of actual logit difference. Independently require actual native y and n from measured p,z and final norm reproduce exactly on original device, and uncorrected FP64 residual projection within 0.25 logit of actual margin on every row. Claim four-unit majority for this panel only if signed sum >= half the strictly positive true margin in both wordings of >=4/5 objects. Keep negative, cancellation, ties, missing. Report how often matched four-unit subsets exceed the frozen group, descriptive only, using the 64 same-layer panels already frozen for this exact question in Phase 3749 (their support as originally recorded).')
lines=parent.prior.lines


def roster():
    previous=[r for r in lines(transfer.OUT/'case_results.jsonl') if r['mode']=='same_train_hue' and r['paired_outcome']=='same' and r['actual']=='yellow']
    assert len(previous)==20 and all(r['predictions']['joint']!='yellow' for r in previous)
    ids={r['case_id'] for r in previous}
    rows=[r for r in lines(parent.FIXED/'questions.jsonl') if r['case_id'] in ids]
    assert len(rows)==10 and {r['noun'] for r in rows}=={'banana','bee','canary','corn','lemon'}
    return rows


def inventory():
    source=read(parent.OUT/'centre-search.json')
    candidates={e['run_id'] for e in source['matching_local_layout']}|{read(parent.OUT/'readback.json')['run_id'],last.RUN,transfer.RUN}
    need={q['prompt']:q for q in roster()};output=[];seen=set()
    for receipt in list(OUT.parent.glob('*/server-receipt.json'))+list((OUT.parent/'routine-work').glob('*/server-receipt.json')):
        dr=receipt.parent;sig=read(receipt);rid=sig['run_id']
        if rid not in candidates or not (dr/'questions.jsonl').is_file():continue
        overlap={q['case_id']:need[q['prompt']]['case_id'] for q in lines(dr/'questions.jsonl') if q.get('prompt') in need and q.get('input_ids')==need[q['prompt']]['input_ids']}
        if not overlap:continue
        coverage={}
        for a in sig['artifacts']:
            f=dr/a['name']
            if not f.is_file() or f.suffix!='.npz' or (rid,f.name) in seen:continue
            seen.add((rid,f.name))
            with np.load(f,allow_pickle=False) as z:
                ids=z['ids'].tolist() if 'ids' in z.files else []
                exact=[overlap[i] for i in ids if i in overlap]
                if exact:
                    coverage[f.name]=dict(rows=exact,keys=z.files)
                    if {'p','z','y','n'}.issubset(z.files):raise ValueError('Complete archived boundary found; reuse before acquiring.')
        output.append(dict(run=rid,exact_prompt_count=len(overlap),native_npz=coverage,
            other_fields=[a['name'] for a in sig['artifacts'] if a['role']=='native_field' and not a['name'].endswith('.npz')]))
    return output


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE));matches={}
    for k,term in [('method',METHOD),('q','黄色'),('q','末层颜色'),('q','写入分差'),('q','同一批物体'),('q','同层等频等幅')]:
        rr=cli.request('/runs?'+urlencode({k:term,'limit':100}))
        matches[term]=dict(total=rr['total'],items=[(r['id'],r['plan']['title'],r['state']) for r in rr['items']])
    fields=('protocol.json','questions.jsonl',*(f'{stage}-B39.npz' for stage in parent.LIMIT))
    parents={key:parent_receipt(cli,dr,names) for key,dr,names in [
        ('paired',transfer.OUT,('case_results.jsonl','conclusion.json')),('raw',last.work(),fields),
        ('controls',last.OUT,('case_results.jsonl','panels.json')),('native',parent.PARENT,('case_results.jsonl','protocol.json'))]}
    disk=inventory()
    names=sorted({n for r in disk if r['run']==read(FULL/'server-receipt.json')['run_id'] for n,d in r['native_npz'].items() if 'clean' in d['keys']})
    if names:parents['old_vocab']=parent_receipt(cli,FULL,tuple(['questions.jsonl',*names]))
    assert all(v['status']=='current_center_verified' for v in parents.values())
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',dict(matches=matches,parents=parents,inventory=disk,source_scope='Accessible same-snapshot fixed-layout receipts and exact prompt/token overlap; previous head run may cover selected vocabulary but lacks p,z,y,n.'))
    print('Verified parents, exact native vocabulary shards:',names,flush=True)


def launch():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE));proof=read(OUT/'centre-search.json')
    assert proof['matches'][METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0 and not (OUT/'run-location.json').exists()
    qs=roster();ids={r['case_id'] for r in qs}
    original=read(last.work()/'protocol.json');spec=original['analysis']['selection']
    packets=[p for p in spec['packets'] if ids.intersection(p)]
    assert set(c for p in packets for c in p if c in ids)==ids
    aq=original['acquisition'];assert parent.snapshot(parent.MDL)==aq['model_snapshot'] and file_sha(parent.MDL/'tokenizer.json')==aq['tokenizer_sha256']
    write_questions(OUT/'questions.jsonl',qs);sha=file_sha(OUT/'questions.jsonl');code=file_sha(SCRIPT)
    cfg=dict(rules=RULE,parents=proof['parents'],packets=packets,colors=spec['colors'],choices=spec['choices'],units=spec['units']['39'],
        dependencies={p.name:file_sha(p) for p in CODE},gpu_wall_cap=CAP)
    plan=original|dict(title='五个稳定答黄物体的末层原生写入与实测色词分差核算',objective=RULE['question'],principle=RULE['account'],
        hypothesis='In these exact ten prompts the four proposed B39 units supply at least half the native yellow versus strongest competing colour-token margin.',
        criteria=RULE['gate'],alternatives='Incoming residual, distributed final MLP write or numerical rounding can explain the margin.',
        entrypoint_sha256=code,execution_args=['worker'],dataset=original['dataset']|dict(id='paired-five-emitted-yellow',revision='v1',case_count=10,
            content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(sorted(ids)),exposure=RULE['material']),
        acquisition=aq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,environment_sha256=digest(parent.runtime_identity()),generation=dict(script_args=['worker'],width=64,batch=12,greedy_steps=1),
            capture=dict(layers=[39],readouts=['last input token'],boundary='Native pre-MLP residual p, rounded down_proj z, final y, final normalized n and individual colour-token logits. Reuse B39 A.')),
        analysis=original['analysis']|dict(method_version=METHOD,selection=cfg,scoring_sha256=digest(RULE),code_sha256=code))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=.75,
        archive_decision='new_acquisition',archive_reason='原题原场有 B39 全宽 A，无同布局末层四个残差和归一化边界；只补十个已见答黄位置，保留原批伴随行。',archive_source_run_id='',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=aq['model_snapshot'],tokenizer_sha256=aq['tokenizer_sha256'],seed=aq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return parent.routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def prior_a(qs):
    bank={}
    for stage in parent.LIMIT:
        with np.load(last.work()/f'{stage}-B39.npz',allow_pickle=False) as f:
            for cid,row in zip(f['ids'].tolist(),f['A_bf16'],strict=True):
                if cid in qs:bank[cid]=row.copy()
    assert set(bank)==set(qs)
    return bank


def decode(x):
    return (x.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def capture(work,qs,spec):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    from real_object_color_native import setup
    from real_object_color_atlas import logits_info
    required={q['case_id'] for q in qs};a0=prior_a(required)
    archived={r['case_id']:r['outputs']['native'] for r in lines(parent.PARENT/'case_results.jsonl')}
    source={q['case_id']:q for q in lines(parent.FIXED/'questions.jsonl')}
    token_ids=sorted(set(sum(spec['choices'],[])));start=monotonic()
    stored={k:[] for k in ('p','z','y','n','logits')};records=[];ids=[]
    with parent.GpuLease(),t.inference_mode():
        model=parent.bounded_engine(Engine)()
        try:
            batches=[setup(model,[source[c] for c in packet]) for packet in spec['packets']]
            for b in range(40):
                with model.block(b) as layer:
                    for packet in batches:
                        valid=packet['valid'];x=packet['x']['native'].cuda()
                        mask=valid[:,None,None,:]&t.ones((64,64),dtype=t.bool,device='cuda').tril()
                        pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                        q,k,v=model.qkv(layer,x,model.rope(x,pos))
                        p=x+layer.self_attn.o_proj(model.attention(layer,q,k,v,mask).reshape_as(x))
                        h=layer.post_attention_layernorm(p);a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                        z=layer.mlp.down_proj(a);y=p+z;packet['x']['native']=y.cpu()
                        if b!=39:continue
                        final=y[:,-1];n=model.decoder.norm(final);logits=model.logits(final);top=logits.argmax(-1)
                        scores=logits_info(logits,spec['choices']);norm=model.decoder.norm
                        exact_n=norm.weight*(final.float()*t.rsqrt(final.float().square().mean(-1,keepdim=True)+norm.variance_epsilon)).to(final.dtype)
                        for j,row in enumerate(packet['qs']):
                            cid=row['case_id']
                            if cid not in required:continue
                            ids.append(cid);ref=archived[cid]
                            rec=dict(case_id=cid,top=int(top[j]),scores=scores[j].cpu().tolist(),exact_top=int(top[j])==ref['id'],
                                exact_scores=scores[j].cpu().tolist()==ref['scores'],exact_A=np.array_equal(a[j,-1].view(t.uint16).cpu().numpy(),a0[cid]),
                                exact_y=t.equal(final[j],(p[j,-1]+z[j,-1])),exact_n=t.equal(n[j],exact_n[j]))
                            for key,val in [('p',p[j,-1]),('z',z[j,-1]),('y',final[j]),('n',n[j]),('logits',logits[j,token_ids])]:
                                stored[key].append(val.contiguous().view(t.uint16).cpu().numpy().copy())
                            records.append(rec)
                if b==0 or (b+1)%5==0:progress('yellow last block; ten required positions',b+1,40,start,model)
        finally:model.close()
    assert set(ids)==required and len(ids)==len(required)
    np.savez_compressed(work/'boundaries.npz',ids=ids,token_ids=token_ids,**{k:np.stack(v) for k,v in stored.items()})
    old={}
    if 'old_vocab' in spec['parents']:
        for name in spec['parents']['old_vocab']['files']:
            if not name.endswith('.npz'):continue
            with np.load(FULL/name,allow_pickle=False) as f:
                for i,c in enumerate(f['ids'].tolist()):
                    if c in required:old[c]=f['clean'][i,token_ids].copy()
    for i,r in enumerate(records):
        r['old_vocab_equal']=bool(np.array_equal(old[r['case_id']],stored['logits'][i])) if r['case_id'] in old else None
    ok=all(all(r[k] for k in ('exact_top','exact_scores','exact_A','exact_y','exact_n')) for r in records)
    save(work/'identity.json',dict(rows=records,passed=bool(ok)))
    print('Native replay gate:',ok,flush=True)


def weights(name,rows=None):
    index=read(parent.MDL/'model.safetensors.index.json')['weight_map'];path=parent.MDL/index[name]
    shape,offset=bf16_range(path,name)
    if rows is None:return decode(np.memmap(path,mode='r',offset=offset,dtype='<u2',shape=shape))
    data=np.memmap(path,mode='r',offset=offset,dtype='<u2',shape=shape)
    return decode(data[rows])


def analyze(work,qs,spec):
    audit={r['case_id']:r for r in read(work/'identity.json')['rows']}
    lookup={q['case_id']:q for q in qs};raw=prior_a(lookup)
    choices=spec['choices'];colours=spec['colors'];colour={t:c for c,g in zip(colours,choices) for t in g}
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    with np.load(work/'boundaries.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist();tokens=f['token_ids'].tolist()
        p,z,y,n,logits=[decode(f[k]) for k in ('p','z','y','n','logits')]
    a=np.stack([decode(raw[c]) for c in ids]);gamma=weights('model.norm.weight');eps=read(parent.MDL/'config.json')['rms_norm_eps']
    wtok=weights('lm_head.weight',tokens);target=[audit[c]['top'] for c in ids]
    other=[t for t in tokens if colour[t]!='yellow'];tied=[];rivals=[]
    for l,t in zip(logits,target):
        assert colour[t]=='yellow'
        largest=max(l[tokens.index(j)] for j in other);ties=[j for j in other if l[tokens.index(j)]==largest]
        tied.append(ties);rivals.append(min(ties))
    w=np.stack([wtok[tokens.index(t)]-wtok[tokens.index(r)] for t,r in zip(target,rivals)])
    inv=1/np.sqrt((y*y).mean(1)+eps);d=w*gamma*inv[:,None]
    per_unit=np.zeros_like(a);z_math=np.empty_like(z)
    for start in range(0,len(gamma),256):
        end=min(start+256,len(gamma));part=weights('model.layers.39.mlp.down_proj.weight',slice(start,end))
        per_unit+=a*(d[:,start:end]@part);z_math[:,start:end]=a@part.T
    fixed=spec['units'];eligible=[r for r in lines(last.OUT/'case_results.jsonl') if r.get('task')=='hue' and r['case_id'] in lookup]
    controls=read(last.OUT/'panels.json');byid={r['case_id']:r for r in eligible}
    retained=np.ones(a.shape[1],dtype=bool);retained[fixed]=False
    result=[];groups={}
    for i,c in enumerate(ids):
        q=lookup[c];t=target[i];r=rivals[i];u=per_unit[i];margin=float(logits[i,tokens.index(t)]-logits[i,tokens.index(r)])
        src=float(p[i]@d[i]);known=float(u[fixed].sum());rest=float(u[retained].sum())
        rounding=[float((z[i]-z_math[i])@d[i]),float((y[i]-p[i]-z[i])@d[i]),
            float(w[i]@(n[i]-gamma*y[i]*inv[i])),float(margin-w[i]@n[i])]
        kk=byid[c]['roster'];m=controls[kk];control_values=[float(u[g['39']].sum()) for g in m['panels']]
        assert len(control_values)==64
        error=abs(src+known+rest+sum(rounding)-margin);residual_error=abs(float(y[i]@d[i])-margin)
        ok=error<1e-5 and residual_error<=.25
        result.append(dict(case_id=c,noun=q['noun'],family_id=q['family_id'],frame=q['frame'],prompt=q['prompt'],position=len(q['input_ids'])-1,
            token_id=q['input_ids'][-1],target=t,target_text=tok.decode([t]),rival=r,rival_text=tok.decode([r]),rival_colour=colour[r],rival_ties=tied[i],
            margin=margin,incoming=src,fixed=known,other=rest,b39_total=known+rest,rounding=rounding,individual=u[fixed].tolist(),rms_inverse=float(inv[i]),
            normalized_projection_error=residual_error,account_error=error,technical_passed=ok,majority=bool(ok and margin>0 and known>=.5*margin),
            controls=control_values,control_median=float(np.median(control_values)),control_at_least=sum(v>=known for v in control_values),match_support=m['status']))
        groups.setdefault(q['noun'],[]).append(result[-1])
    np.savez_compressed(work/'all-b39-writes.npz',ids=ids,logit_contribution=per_unit)
    write_questions(work/'case_results.jsonl',result)
    passed=all(r['technical_passed'] for r in result);both=sum(len(g)==2 and all(r['majority'] for r in g) for g in groups.values())
    report=dict(technical_passed=passed,prompts=len(result),objects=len(groups),both_wordings_majority=both,majority_gate=bool(passed and both>=4),
        positive=sum(r['fixed']>0 for r in result),old_vocab_equal=[v['old_vocab_equal'] for v in audit.values() if v['old_vocab_equal'] is not None],
        max_account_error=max(r['account_error'] for r in result),max_projection_error=max(r['normalized_projection_error'] for r in result),
        max_rounding_by_source=np.max(np.abs([r['rounding'] for r in result]),axis=0).tolist(),causal_intervention=False)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';html=VIEW.read_text(encoding='utf8')
    html=html.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    payload=dict(rows=result,units=fixed,
        contribution_bytes=[b64encode(v.astype('<f8').tobytes()).decode('ascii') for v in per_unit],
        activation_bytes=[b64encode(raw[c].astype('<u2').tobytes()).decode('ascii') for c in ids])
    (work/'yellow-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    return report


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS']);plan=read(qp.parent/'protocol.json')
    spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(Path(__file__))==plan['entrypoint_sha256'] and file_sha(qp)==plan['dataset']['questions_file_sha256']
    assert all(file_sha(p)==spec['dependencies'][p.name] for p in CODE)
    if sys.argv[1]=='capture':return capture(work,qs,spec)
    declared={}
    def keep(f,role):
        declared[f]=role;save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in declared.items()]))
    for f in (OUT/'centre-search.json',VIEW,QA):
        shutil.copyfile(f,work/f.name);keep(f.name,'reproducibility')
    start=monotonic();report={}
    try:
        for key,src in [('paired',transfer.OUT),('raw',last.work()),('controls',last.OUT),('native',parent.PARENT),('old_vocab',FULL)]:
            if key in spec['parents']:assert all(file_sha(src/k)==v for k,v in spec['parents'][key]['files'].items())
        start=monotonic();print('Starting one GPU worker 0/40; wall cap 120 s.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'capture'],timeout=CAP,check=True)
        report['gpu_worker_wall_seconds']=round(monotonic()-start,2)
        keep('boundaries.npz','native_field');keep('identity.json','reproducibility')
        audit=read(work/'identity.json')
        if not audit['passed']:
            report.update(stopped='native identity',technical_passed=False);write_questions(work/'case_results.jsonl',audit['rows']);save(work/'conclusion.json',report);return
        with parent.threadpool_limits(limits=2):report.update(analyze(work,qs,spec))
        keep('all-b39-writes.npz','derived');keep('yellow-3d.html','derived');save(work/'conclusion.json',report)
        subprocess.run(['node',str(QA),str(work)],check=True,timeout=90);keep('browser-check.json','reproducibility')
    except Exception as exc:
        report['failure']=dict(kind=type(exc).__name__,reason=str(exc))
        if not (work/'case_results.jsonl').exists():write_questions(work/'case_results.jsonl',[report])
        for name,role in [('boundaries.npz','native_field'),('identity.json','reproducibility')]:
            if (work/name).exists():keep(name,role)
        save(work/'conclusion.json',report);raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json');assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center);parent.readback(center,OUT,loc['run_id'],receipt)
    save(OUT/'server-receipt.json',receipt)
    for name in ('case_results.jsonl','conclusion.json','boundaries.npz','all-b39-writes.npz','identity.json','yellow-3d.html','browser-check.json'):
        path=work/name
        if path.exists() and not (OUT/name).exists():os.link(path,OUT/name)
    print('Private downloads verified:',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','capture'):worker()
    else:
        checked_dir(OUT,768<<20,operation='黄色末层原值核算');sys.exit({'search':search,'launch':launch,'readback':read_back}[sys.argv[1]]())
