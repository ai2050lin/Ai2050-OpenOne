"""Trace the frozen yellow margins into B39 and separate its forty attention-head writes."""
import argparse
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlencode
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=ROOT/'tests/gpt5';sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(ROOT)]
import yellow_output_account as old
from yellow_output_account import parent,lines,Client,Center,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,checked_dir,validate_plan,parent_receipt,write_questions

OUT=old.OUT.parent/'yellow_layer_account_v1'
METHOD='yellow-layer-account.v1'
SCRIPT=HERE/'yellow_layer_account.py'
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_yellow_layer_account.cjs'
CAP=120
CODE=(SCRIPT,VIEW,QA,old.SCRIPT,parent.SCRIPT,HERE/'real_object_color_native.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py')
RULE=dict(question='Does the final yellow-versus-other-colour margin carried into the final MLP already exist before B39 attention, or do B39 heads write its majority?',
    material='The same ten exposed CoDa Single inputs for five objects. Reuse native B39 post-attention residual, final residual and final normalized vector, exact individual-token scores and frozen target/rival from Phase 3751. Do not infer a population memory effect; no new families or interventions.',
    contrasts='Primary uses each original strongest competing other-colour token (archived tie-breaking unchanged). Paired diagnostic uses the SAME exact competitor ID for BOTH wordings: compare twice against each distinct native competitor frozen for the noun. Identical rivals produce only one comparison, flag it as shared. No new rival ranking or selection.',
    capture='One serial Qwen3-14B BF16 native forward using the three exact original 12x64 packets. Capture missing answer-position B39 input, 40 x 128 concatenated native head outputs before O, and actual O output before addition. During that same forward retain block inputs B0..B39 at only these ten answer positions; no extra forward or tokens for the secondary layer profile. Reuse B39 post-attention and final residual from parent. Stop interpretation if recomputed p or final y or final normalized output or individual 48 logits or actual top ID differs by one bit.',
    calculation='Fixed final normalization d=s*gamma*(Wout[target]-Wout[rival]). Compute incoming=dot(x39,d), every c_h=dot(head_h, O[:,h]^T*d), O rounding=dot(native_O,d)-sum(c_h), residual add rounding=dot(p-x39-native_O,d). Compare to the original dot(p,d) and fixed actual margin. Independently approximate native O-vector from O @ head outputs, require BF16 agreement within one local ULP plus 1e-6 on all coordinates, report relative errors. Record incoming, every head and channel, signed cancellation, rounding, final MLP+later. Secondary profile reads dot(x_l,d) from B0 to B39 and archived final y; report earliest block OUTPUT at which projection stays positive or stays >=0.5 of the observed margin for the rest of the model. This is retrospective projection on two fixed output rows, not intermediate predictions or semantic onset.',
    gates='Before interpreting require ten native identities, per-coordinate O reconstruction within the declared ULP tolerance, additive identity error <1e-5, and absolute combined O/add rounding <=0.25 logit on all frozen contrasts. Primary alternative A: >half the strictly positive FINAL margin already at input to B39, on both frames for >=4/5 nouns. Alternative B: net signed sum of B39 head writes >half the final margin on both frames for >=4/5 nouns. Evaluate independently; include per-noun and same-rival sensitivity, negative writes and ties. Head IDs descriptive, no post hoc causal nomination or head selection for interventions.',
    budget='120 GPU-worker wall seconds maximum, no group removal or new family/lockbox consumption. All subsequent algebra on CPU.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE));matches={}
    for k,term in [('method',METHOD),('q','末层四单元'),('q','末层原生写入'),('q','末层注意力'),('q','黄色'),('q','八头阻断'),('q','同一批物体')]:
        page=cli.request('/runs?'+urlencode({k:term,'limit':100}))
        matches[term]=dict(total=page['total'],runs=[(r['id'],r['plan']['title'],r['state']) for r in page['items']])
    source=parent_receipt(cli,old.OUT,('protocol.json','questions.jsonl','identity.json','case_results.jsonl','boundaries.npz','conclusion.json','cross-archive-replay-audit.json'))
    assert source['current_receipt_sha256']==read(old.OUT/'readback.json')['receipt_sha256']
    # Retain the accessible exact-input audit; look up each current manifest's native fields.
    inv=read(old.OUT/'centre-search.json')['inventory'];candidates={row['run'] for row in inv}|{source['run_id']}
    relevant={}
    for rid in sorted(candidates):
        rr=cli.request('/runs/'+rid+'/receipt')
        relevant[rid]=[a['name'] for a in rr['artifacts'] if a['role']=='native_field' or a['name'].endswith('.npz')]
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',dict(matches=matches,parent=source,exact_inputs=inv,files=relevant,
        missing='The old terminal boundaries start after attention; archived pooled eight-head object-span scores and selected logits are not all B39 pre-O channels or the B39 input residual. Search scope is current assessed runs and exact-input receipts.'))
    print([(k,v['total']) for k,v in matches.items()],flush=True)


def launch():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE));proof=read(OUT/'centre-search.json')
    assert proof['matches'][METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0 and not (OUT/'run-location.json').exists()
    original=read(old.OUT/'protocol.json');aq=original['acquisition'];previous=original['analysis']['selection']
    assert parent.snapshot(parent.MDL)==aq['model_snapshot'] and file_sha(parent.MDL/'tokenizer.json')==aq['tokenizer_sha256']
    shutil.copyfile(old.OUT/'questions.jsonl',OUT/'questions.jsonl')
    assert file_sha(OUT/'questions.jsonl')==aq['questions_file_sha256']
    cfg=dict(rules=RULE,parent=proof['parent'],packets=previous['packets'],dependencies={p.name:file_sha(p) for p in CODE},
        gpu_worker_cap=CAP,heads=40,channels=128)
    code=file_sha(SCRIPT)
    plan=original|dict(title='十道无档案答黄原题的入层残差与 B39 四十头写入',objective=RULE['question'],principle=RULE['calculation'],
        hypothesis='At least four of five nouns in both wordings carry a majority of their actual yellow lead before final attention.',
        alternatives='Final attention may supply a majority or cancel an earlier lead.',criteria=RULE['gates'],entrypoint_sha256=code,
        acquisition=aq|dict(entrypoint_sha256=code,code_sha256=code,environment_sha256=digest(parent.runtime_identity()),
            capture=dict(layers=list(range(40)),readouts=['last input token'],boundary='All block input residuals; final-block pre-O head channels and actual native O output before residual addition.')),
        analysis=original['analysis']|dict(method_version=METHOD,selection=cfg,scoring_sha256=digest(RULE),code_sha256=code))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=.5,
        archive_decision='new_acquisition',archive_reason='同题已有 B39 注意力之后的边界；补缺失的 B39 入层残差、原生逐头通道和 O 输出，在同一遍保留答前逐块输入。',archive_source_run_id='',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=aq['model_snapshot'],tokenizer_sha256=aq['tokenizer_sha256'],seed=aq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return parent.routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def capture(work,qs,spec):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    from real_object_color_native import setup
    required={q['case_id'] for q in qs};source={q['case_id']:q for q in lines(parent.FIXED/'questions.jsonl')}
    with np.load(old.OUT/'boundaries.npz') as f:
        ids=f['ids'].tolist();tokens=f['token_ids'].tolist();refs={k:f[k] for k in ('p','y','n','logits')}
    assert set(ids)==required
    targets={r['case_id']:r['target'] for r in lines(old.OUT/'case_results.jsonl')}
    jof={c:j for j,c in enumerate(ids)};profiles=np.empty((len(ids),40,5120),dtype='<u2')
    heads=np.empty((len(ids),40,128),dtype='<u2');out=np.empty((len(ids),5120),dtype='<u2');audit={}
    def bits(a):return a.contiguous().view(t.uint16).cpu().numpy()
    started=monotonic()
    with parent.GpuLease(),t.inference_mode():
        m=parent.bounded_engine(Engine)()
        try:
            batches=[setup(m,[source[c] for c in packet]) for packet in spec['packets']]
            for b in range(40):
                with m.block(b) as layer:
                    for batch in batches:
                        pairs=[(i,jof[r['case_id']]) for i,r in enumerate(batch['qs']) if r['case_id'] in required]
                        valid=batch['valid'];x=batch['x']['native'].cuda()
                        for i,j in pairs:profiles[j,b]=bits(x[i,-1])
                        mask=valid[:,None,None,:]&t.ones((64,64),dtype=t.bool,device='cuda').tril()
                        pos=(valid.cumsum(-1)-1).masked_fill(~valid,0);q,k,v=m.qkv(layer,x,m.rope(x,pos))
                        head=m.attention(layer,q,k,v,mask);assert head.shape==(12,64,40,128)
                        o=layer.self_attn.o_proj(head.reshape_as(x));p=x+o
                        h=layer.post_attention_layernorm(p);a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                        y=p+layer.mlp.down_proj(a);batch['x']['native']=y.cpu()
                        if b!=39:continue
                        n=m.decoder.norm(y[:,-1]);logits=m.logits(y[:,-1]);top=logits.argmax(-1)
                        for i,j in pairs:
                            heads[j]=bits(head[i,-1]);out[j]=bits(o[i,-1]);cid=ids[j]
                            audit[cid]={k:bool(np.array_equal(bits(value),refs[k][j])) for k,value in (
                                ('p',p[i,-1]),('y',y[i,-1]),('n',n[i]),('logits',logits[i,tokens]))}
                            audit[cid]['top']=int(top[i])==targets[cid]
                if b==0 or (b+1)%5==0:progress('ten yellow positions, incoming residual and terminal heads',b+1,40,started,m)
        finally:m.close()
    np.savez_compressed(work/'incoming-heads.npz',ids=ids,block_inputs=profiles,head_channels=heads,attention_output=out)
    ok=set(audit)==required and all(all(v.values()) for v in audit.values());save(work/'identity.json',dict(passed=ok,rows=audit))
    print('Exact archived boundaries and words:',ok,flush=True)


def analyze(work):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    prev={r['case_id']:r for r in lines(old.OUT/'case_results.jsonl')};gamma=old.weights('model.norm.weight')
    eps=read(parent.MDL/'config.json')['rms_norm_eps'];O=old.weights('model.layers.39.self_attn.o_proj.weight')
    with np.load(work/'incoming-heads.npz') as f:
        ids=f['ids'].tolist();x=old.decode(f['block_inputs']);heads=old.decode(f['head_channels']);o=old.decode(f['attention_output'])
    with np.load(old.OUT/'boundaries.npz') as f:
        assert f['ids'].tolist()==ids
        p,y,logits=[old.decode(f[k]) for k in ('p','y','logits')];tokens=f['token_ids'].tolist()
    config=read(parent.MDL/'config.json');assert not config.get('attention_bias',False) and O.shape==(5120,5120)
    W=old.weights('lm_head.weight',tokens);s=1/np.sqrt((y*y).mean(1)+eps)
    ofp=heads.reshape(len(ids),5120)@O.T
    ulp=np.exp2(np.maximum(-126,np.floor(np.log2(np.maximum(np.abs(o),2.**-126))))-7)
    diff=np.abs(ofp-o);tol=ulp+1e-6
    errors=dict(max_abs=float(diff.max()),max_ratio_to_tolerance=float((diff/tol).max()),out_of_tolerance=int((diff>tol).sum()),
        max_relative_l2=float((np.linalg.norm(diff,axis=1)/np.linalg.norm(o,axis=1)).max()))
    rendered=[];primary=[];result=[];allchannels=[]
    for i,c in enumerate(ids):
        r=prev[c];own=r['rival'];target=r['target']
        rivals=sorted({a['rival'] for a in prev.values() if a['noun']==r['noun']})
        for rival in [own,*[v for v in rivals if v!=own]]:
            d=(W[tokens.index(target)]-W[tokens.index(rival)])*gamma*s[i]
            contribution=heads[i]*(O.T@d).reshape(40,128)
            per=contribution.sum(1);total=float(per.sum());xb=x[i]@d
            margin=float(logits[i,tokens.index(target)]-logits[i,tokens.index(rival)])
            incoming=float(xb[-1]);post=float(p[i]@d);earlier=list(map(float,xb))+[float(y[i]@d)]
            projection_round=float(o[i]@d-total);add_round=float((p[i]-x[i,-1]-o[i])@d)
            error=abs(post-incoming-total-projection_round-add_round)
            def sustained(level,strict):
                for b in range(40):
                    if all((v>level if strict else v>=level) for v in earlier[b+1:]):return b
                return None
            if rival==own:
                assert abs(post-r['incoming'])<1e-8 and margin==r['margin']
            info=dict(case_id=c,noun=r['noun'],family_id=r['family_id'],frame=r['frame'],prompt=r['prompt'],position=r['position'],token_id=r['token_id'],
                target=target,target_text=tok.decode([target]),rival=rival,rival_text=tok.decode([rival]),primary=rival==own,margin=margin,incoming=incoming,
                heads=per.tolist(),net_heads=total,positive_heads=float(per[per>0].sum()),negative_heads=float(per[per<0].sum()),
                post_attention=post,projection_round=projection_round,addition_round=add_round,after_attention_to_final=margin-post,account_error=error,
                native_O_within_tolerance=not bool((diff[i]>tol[i]).any()),profile=earlier,first_sustained_positive_block=sustained(0,True),
                first_sustained_half_block=sustained(.5*margin,False),early_majority=bool(margin>0 and incoming>.5*margin),
                head_majority=bool(margin>0 and total>.5*margin))
            result.append(info);allchannels.append(contribution)
            if rival==own:primary.append(info)
            rendered.append(dict(**info,head_values=heads[i].tolist(),channel_contributions=contribution.tolist()))
    all_ok=not errors['out_of_tolerance'] and all(r['account_error']<1e-5 and abs(r['projection_round']+r['addition_round'])<=.25 for r in result)
    def pairs(key):return sum(all(r[key] for r in primary if r['noun']==noun) for noun in {r['noun'] for r in primary})
    counts={label:pairs(label) for label in ('early_majority','head_majority')}
    report=dict(technical_passed=all_ok,native_identity_prompts=10,primary_prompts=len(primary),pair_fixed_rival_records=len(result),objects=5,
        both_frames_counts=counts,early_majority_gate=all_ok and counts['early_majority']>=4,head_majority_gate=all_ok and counts['head_majority']>=4,
        vector_reconstruction=errors,max_margin_account_error=max(r['account_error'] for r in result),causal_intervention=False)
    np.savez_compressed(work/'head-writes.npz',ids=[r['case_id'] for r in result],rivals=[r['rival'] for r in result],contribution=np.stack(allchannels))
    write_questions(work/'case_results.jsonl',result)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (work/'heads-3d.html').write_text(html.replace('__DATA__',json.dumps(rendered,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    return report


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(Path(__file__))==plan['entrypoint_sha256'] and file_sha(qp)==plan['dataset']['questions_file_sha256']
    assert all(file_sha(p)==spec['dependencies'][p.name] for p in CODE)
    if sys.argv[1]=='capture':return capture(work,qs,spec)
    report={};declared={}
    def keep(k,v):
        declared[k]=v;save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=f,role=role,retention='important' if role=='native_field' else 'core') for f,role in declared.items()]))
    for f in (OUT/'centre-search.json',VIEW,QA):
        shutil.copyfile(f,work/f.name);keep(f.name,'reproducibility')
    try:
        assert all(file_sha(old.OUT/n)==h for n,h in spec['parent']['files'].items())
        print('Native serial GPU replay 0/40; wall cap 120 seconds.',flush=True);start=monotonic()
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'capture'],check=True,timeout=CAP)
        report['gpu_worker_wall_seconds']=round(monotonic()-start,2);keep('identity.json','reproducibility');keep('incoming-heads.npz','native_field')
        audit=read(work/'identity.json')
        if not audit['passed']:
            report.update(stopped='native identity',technical_passed=False);write_questions(work/'case_results.jsonl',[dict(case_id=c,**v) for c,v in audit['rows'].items()]);save(work/'conclusion.json',report);return
        with parent.threadpool_limits(limits=2):report.update(analyze(work))
        keep('head-writes.npz','derived');keep('heads-3d.html','derived');save(work/'conclusion.json',report)
        subprocess.run(['node',str(QA),str(work)],check=True,timeout=90);keep('browser-check.json','reproducibility')
    except Exception as exc:
        report['failure']=dict(kind=type(exc).__name__,reason=str(exc));save(work/'conclusion.json',report)
        if not (work/'case_results.jsonl').exists():write_questions(work/'case_results.jsonl',[report])
        for n,v in [('identity.json','reproducibility'),('incoming-heads.npz','native_field')]:
            if (work/n).exists():keep(n,v)
        raise


def read_back():
    from urllib.request import Request
    from urllib.error import URLError
    from http.client import IncompleteRead
    from c022_b28_b38_preflight import check_sealed
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch']);run=loc['run_id']
    receipt=read(record/'server-receipt.json');cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    assert receipt['run_id']==run and receipt==cli.request('/runs/'+run+'/receipt?verify=true') and receipt['readback_verified']
    center.request('/api/test-archive/runs/'+run,public=True,expected=401)
    raw=next((a for a in receipt['artifacts'] if a['role']=='native_field'),None)
    if raw:center.request('/api/test-archive/objects/'+raw['sha256'],public=True,expected=401)
    count=0
    for a in receipt['artifacts']:
        path=work/a['name'];assert path.stat().st_size==a['size'] and file_sha(path)==a['sha256']
        with path.open('rb') as f:
            for start in range(0,a['size'],512*1024):
                part=f.read(512*1024);end=start+len(part)-1
                req=Request(CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256'],headers={**cli.auth,'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
                for attempt in range(3):
                    try:
                        with cli.http.open(req,timeout=45) as resp:
                            if resp.status==206:assert resp.headers['Content-Range']==f"bytes {start}-{end}/{a['size']}" and resp.read(len(part)+1)==part
                            else:assert resp.status==200 and resp.read(a['size']+1)==path.read_bytes()
                        break
                    except (TimeoutError,URLError,IncompleteRead):
                        if attempt==2:raise
                count+=1
                if count%10==0:print('Read back',count,'ranges',flush=True)
    check_sealed(center);center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    save(OUT/'readback.json',dict(run_id=run,receipt_sha256=receipt['receipt_sha256'],all_objects_read_back=True,verified_ranges=count,
        objects=[a['name'] for a in receipt['artifacts']],anonymous_status=401,external_participation=False,old_confirmations_and_v3_sealed=True))
    save(OUT/'server-receipt.json',receipt)
    for name in ('conclusion.json','case_results.jsonl','heads-3d.html','incoming-heads.npz','head-writes.npz','identity.json','browser-check.json'):
        if (work/name).is_file() and not (OUT/name).exists():os.link(work/name,OUT/name)
    print('Verified private artifacts:',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('capture','worker'):worker()
    else:
        checked_dir(OUT,512<<20,operation='无档案答黄的入层残差与四十头读出');sys.exit({'search':search,'launch':launch,'readback':read_back}[sys.argv[1]]())
