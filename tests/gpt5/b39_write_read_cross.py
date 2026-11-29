"""Prospective within-family test of B39 blue/yellow writes and terminal readout."""
from itertools import batched
import os
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_blue_yellow_product as previous
import color_cross_14b as cross
from long_color_binding_material import NOTES, spans, validate_pair
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save, runtime_identity
from shared.dist_protocol.test_archive import file_sha, digest, validate_plan

source = cross.source
ENTRY = ROOT/'tests/gpt5/b39_write_read_cross.py'
OUT = ENTRY.parent/'result/b39_write_read_cross_v1'
UNITS = previous.UNITS
FRAMES = ('lookup','report')
SEED = 312501
RULES = dict(units=UNITS, arms=['G','U','GU'], frames=FRAMES, seed=SEED,
    sample='32 previously unseen family codes, permuted neutral backgrounds; both query wordings and both color assignments per family. Shared archival vocabulary. No external corpus generalization.',
    behavior='Both frames pass original four length/location cells with paired margin, paired first token and direction >=75%; complete six-token greedy answer >=75% per cell and target. Any missing cell stops interventions.',
    forecast='Before intervention seal previous product, additive and constant forecasts on all 128 recipients using clean and natural opposite-color donor GU, no fitted coefficients from new families. Primary N=clean minus native GU edit. Both target colors and both frames must beat mean and additive by 2% MSE, with simultaneous paired family-bootstrap lower gain >0, 40000 draws Bonferroni 8.',
    numeric='Same full-vocabulary baseline and restore as natural model at original batch and padded shape, drift vs behavior <=0.20 with exact top1. Control dose/actual in [0.9,1.1], minimum dose .01. Report failed rows. At least 24 complete families per target for read/write comparisons.',
    cross='Four cells of exact final margin at reader r_j plus actual BF16 GU displacement d_k (j,k=lookup/report). Normalize both writes to smaller native dose within the family and target. Actual applied dose/target and rotated dose/actual within 10% in every cell. Crosses are constructed. Write contrast averaged over two readers, reader contrast averaged over both writes; their sum equals diagonal gap. Use net loss vs rotated control. Opposite signs in both natural native means with |mean|>=.10 and simultaneous CI excluding zero required to call reversal. For attribution additionally require same reversal on normalized diagonals; compare magnitudes via CI paired family contributions. Correct CIs across 12 for reversal and dominance. Otherwise descriptive only.',
    derivative='Independent per-case gradient of actual target-vs-rival logsumexp margin w.r.t. terminal residual, original final RMSNorm/head and BF16 computational graph. Compare first-order loss -grad dot actual write with exact N. Fixed-scale DLA optional, not substituted.',
    boundary='For claims about natural first-token changes: clean correct top1, strongest other color is top competing token outside correct aliases and target-vs-rival margin in (0,1]. At least 24 independent eligible families per target and frame. Otherwise only count observed top1 changes and record the shortfall.')


def versions():
    return cross.versions() | {p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,previous.SCRIPT)}


def parent():
    close = cross.read(previous.OUT/'closeout.json')
    path = Path(close['path'])
    proof = cross.read(path/'server-receipt.json')
    expected = '60f453a184193e2aebe2f0eb497f6b6aa5f6e929ceb68ed1ec15b3e4bcbaf752'
    known = {a['name']:a['sha256'] for a in proof['artifacts']}
    if (proof['receipt_sha256']!=expected or not proof['readback_verified']
            or file_sha(path/'conclusion.json')!=known['conclusion.json']):
        raise ValueError('Previous fit receipt mismatch')
    return close, cross.read(path/'conclusion.json')['fits']


def questions(tok):
    choices = {c:[tok.encode(w,add_special_tokens=False) for w in (c,c+'色')] for c in '蓝黄'}
    if any(len(a)!=1 for v in choices.values() for a in v):
        raise ValueError('multi-token answer')
    choices = {c:[a[0] for a in v] for c,v in choices.items()}
    if len(set(sum(choices.values(),[])))!=4:
        raise ValueError('overlapping answer aliases')
    rows = []
    for i in range(32):
        family = f'by-optical-{921700+i}'
        labels = [f'{prefix}{921700+i}' for prefix in ('MX','VP','JG','SF')]
        target, early, length = i%2, (i//2)%2==0, ('standard','extended')[(i//4)%2]
        notes = random.Random(SEED+i).sample(NOTES,len(NOTES))
        key = labels[target]
        asks = [[f'记录中的样片 {key} 是什么颜色？请只回答颜色。'],
                [f'请写出样片 {key} 的登记颜色。只回答颜色。',f'根据记录，样片 {key} 是什么颜色？只写颜色。',
                 f'请查明样片 {key} 的登记颜色，只写颜色。',f'查询样片 {key} 的登记颜色。请只回答颜色。',
                 f'样片 {key} 登记的颜色是什么？请只回答颜色。']]
        def wrap(s):
            return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        def tokens(s):
            return tok.encode(wrap(s),add_special_tokens=False)
        for frame,opts in zip(FRAMES,asks,strict=True):
            pair = []
            for arm,assigned in enumerate(('蓝黄','黄蓝')):
                records = [f'样片 {n} 的滤片登记为「{c}」。' for n,c in zip(labels,assigned+'白黑',strict=True)]
                k = (5 if early else 10)+(3 if length=='extended' else 0)
                body = ['光学样片室当班抄录。',*notes[:k],records[2],records[0],notes[k],records[1],records[3]]
                ask = next((x for x in opts if len(tokens('。\n'+x))==len(tokens('。\n'+asks[0][0]))),None)
                if ask is None:
                    raise ValueError('No equal-token question phrasing for '+key)
                for end in range(k+2,len(notes)+1):
                    user = '\n'.join([*body,*notes[k+1:end],ask])
                    full = wrap(user)
                    enc = tok(full,add_special_tokens=False,return_offsets_mapping=True)
                    ids=enc['input_ids']
                    if len(ids)>=(480 if length=='standard' else 680) and end>=k+9:
                        break
                positions=spans(enc['offset_mapping'],full,{'record0':records[0],'record1':records[1]})
                slots=[next(j for j,(a,b) in enumerate(enc['offset_mapping']) if a<=full.index(records[n])+records[n].index(c)<b)
                       for n,c in enumerate(assigned)]
                if len(ids)>source.PAD-6:
                    raise ValueError('padding budget')
                pair.append(dict(case_id=f'{family}-{frame}-{arm}',family_id=family,arm=arm,split=frame,frame=frame,
                    palette='蓝黄',length=length,early=early,labels=labels,choices=choices,expected=assigned[target],
                    target=target,assigned=list(assigned),input=user,prompt=full,
                    token=dict(ids=ids,slots=slots,regions=positions,read=len(ids)-1)))
            validate_pair(pair)
            rows.extend(pair)
        for a,b in zip(rows[-4:-2],rows[-2:],strict=True):
            if (a['input'].rsplit('\n',1)[0]!=b['input'].rsplit('\n',1)[0] or a['input']==b['input']
                    or a['token']['read']!=b['token']['read'] or a['token']['slots']!=b['token']['slots']):
                raise ValueError('Frame crossover not isolated')
    return rows


def prepare():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='B39 交叉读写')
    close,fits=parent()
    query=cross.read(OUT/'query-blue-yellow.json')
    if close['run'] not in {r['id'] for r in query['items']}:
        raise ValueError('Missing historical search')
    qs=questions(AutoTokenizer.from_pretrained(source.prior.MODEL,local_files_only=True))
    old_prompts={q['prompt'] for q in cross.lines(previous.SOURCE/'questions.jsonl')}
    if any(q['prompt'] in old_prompts for q in qs) or len({q['prompt'] for q in qs})!=128:
        raise ValueError('Repeated exact prompt')
    qpath=OUT/'questions.jsonl'
    source.prior.jsonl(qpath,qs)
    sha=file_sha(qpath)
    old=cross.read(previous.SOURCE/'protocol.json')
    code=versions()
    rules=RULES|dict(source_files=code,parent=close['run'],receipt=close['receipt'],
                     coefficients={c:v['coefficients'] for c,v in fits.items()})
    plan=old|dict(title='蓝黄同一家族交叉问法的 B39 门、值写入与终端读出',
        objective='分开问法改变四单元写入与改变输出读出背景的作用。',hypothesis='原写入或读出可预测新家族的分差方向。',
        principle='每个新家族同时使用两种等长问法及两种颜色分配；独立过行为门后用冻结预测、分别换 G/U 与交换写入和读出背景检验。',
        criteria=RULES['numeric'],alternatives='旧题类型与家族混杂、末端读出、剂量或舍入均可能影响分差。',
        dataset=dict(id='optical-specimen-blue-yellow',revision='1',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([(q['family_id'],q['case_id']) for q in qs]),exposure=RULES['sample']),
        acquisition=old['acquisition']|dict(seed=SEED,inputs_sha256=digest([q['token']['ids'] for q in qs]),questions_file_sha256=sha,
            code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],readouts=['last prompt token'],boundary='pre final norm residual; B39 G/U/A and actual residual displacements')),
        analysis=old['analysis']|dict(method_version='b39-write-read-cross.v1',selection=rules,scoring_sha256=digest(rules),code_sha256=digest(code)),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(cross.read(OUT/'plan.json'))!=digest(plan):
        raise ValueError('Frozen plan already exists')
    save(OUT/'plan.json',plan)
    print(len(qs),digest(plan),flush=True)


def last_layer(model,layer,p):
    t=model.t
    x=p['layers'][39].cuda()
    site=(t.arange(len(x),device='cuda'),p['c'].cuda())
    q,k,v=model.qkv(layer,x,[angle.cuda() for angle in p['angles']])
    h=model.attention(layer,q,k,v,p['mask'].cuda())
    post=x+layer.self_attn.o_proj(h.reshape(*x.shape[:-1],model.width).contiguous())
    n=layer.post_attention_layernorm(post)
    g,u=layer.mlp.gate_proj(n),layer.mlp.up_proj(n)
    a=layer.mlp.act_fn(g)*u
    y=(post+layer.mlp.down_proj(a))[site]
    if not np.array_equal(cross.cpu(model.logits(y)),p['logits']):
        raise ValueError('B39 replay differs from native full vocabulary')
    return dict(mid=cross.cpu(a[site]),post=cross.cpu(post[site]),r=cross.cpu(y),
                gua=cross.cpu(t.stack([v[site][:,UNITS] for v in (g,u,a)],dim=1)))


def forecasts(model,questions,work,fits,artifacts):
    predictions={}
    for i,chunk in enumerate(batched(questions,16)):
        panels=source.panels_for(model,chunk,time.monotonic(),True)
        with model.block(39) as layer:
            for pi,p in enumerate(panels):
                raw=last_layer(model,layer,p)
                qs=p['rows']
                name=f'clean-{4*i+pi:03d}.npz'
                np.savez_compressed(work/name,case_ids=[q['case_id'] for q in qs],**raw)
                artifacts.append(dict(path=name,role='native_field',retention='important'))
                for k,q in enumerate(qs):
                    features=previous.features(raw['gua'][k],raw['gua'][k^1])
                    coeff=fits[q['expected']]
                    result={'mean':coeff['product']['intercept']}
                    for method in ('product','additive'):
                        f=coeff[method]
                        result[method]=float((np.asarray(features[method])-f['center'])/f['scale']@np.asarray(f['slope'])+f['intercept'])
                    predictions[q['case_id']]=result
        del panels
    save(work/'forecasts.json',predictions)
    artifacts.append(dict(path='forecasts.json',role='derived',retention='important'))
    return predictions


def measure(model,layer,qs,work,index,records,predictions):
    t=model.t
    name=f'clean-{index:03d}.npz'
    with np.load(work/name,allow_pickle=False) as z:
        if z['case_ids'].tolist()!=[q['case_id'] for q in qs]:
            raise ValueError('case order')
        raw={key:t.as_tensor(z[key],device='cuda',dtype=t.bfloat16) for key in ('mid','post','r','gua')}
    a,post,r,gua=[raw[key] for key in ('mid','post','r','gua')]
    idx=t.arange(4,device='cuda')
    site=(idx,t.tensor([q['token']['read'] for q in qs],device='cuda'))
    donor=idx^1
    other=idx^2
    dense=a.new_zeros((4,source.PAD,a.shape[-1]))
    def write(mid):
        dense[site]=mid
        return post+layer.mlp.down_proj(dense)[site]
    def readouts(y):
        logits=cross.cpu(model.logits(y))
        return source.get_margins(logits,qs),logits.argmax(1)
    clean=cross.cpu(model.logits(r))
    clean_m=source.get_margins(clean,qs)
    if not t.equal(write(a),r):
        raise ValueError('Per-position down projection disagrees with the full native calculation')
    for j,q in enumerate(qs):
        row=records[q['case_id']]
        if abs(row['signed_margin']-clean_m[j])>.20 or row['actual_token_id']!=int(clean[j].argmax()):
            raise ValueError('Behavior and clean intervention readout disagree')
        rival=clean[j].copy()
        rival[q['choices'][q['expected']]]=-np.inf
        boundary=(row['correct_first_token'] and rival.argmax() in q['choices'][row['rival']] and 0<clean_m[j]<=1)
        row.update(native_file=name,native_row=j,position=q['token']['read'],token_id=q['token']['ids'][-1],
                   clean=float(clean_m[j]),boundary=bool(boundary),forecasts=predictions[q['case_id']],missing=None)
    options=t.tensor([[q['choices'][q['expected']],q['choices'][records[q['case_id']]['rival']]] for q in qs],device='cuda')
    with t.enable_grad():
        leaf=r.detach().requires_grad_(True)
        z=model.logits(leaf).float()
        scores=z[idx[:,None,None],options].logsumexp(dim=-1)
        grad=t.autograd.grad((scores[:,0]-scores[:,1]).sum(),leaf)[0].float()
    g,u,na=gua.unbind(1)
    changes={'G':layer.mlp.act_fn(g[donor])*u,'U':layer.mlp.act_fn(g)*u[donor],'GU':na[donor]}
    delta={}
    for key,value in changes.items():
        mid=a.clone()
        mid[:,UNITS]=value
        y=write(mid)
        d=y.float()-r.float()
        delta[key]=d
        ctrl=source.rotated(r,d)
        dose=d.norm(dim=-1)
        cd=(ctrl.float()-r.float()).norm(dim=-1)
        edit,et=readouts(y)
        control,ct=readouts(ctrl)
        mid[:,UNITS]=na
        restored=write(mid)
        if not t.equal(restored,r) or not np.array_equal(cross.cpu(model.logits(restored)),clean):
            raise ValueError('Full vocabulary restore failed')
        first_order=-(grad*d).sum(dim=-1)
        for j,q in enumerate(qs):
            records[q['case_id']]['effects'][key]=dict(edit=float(edit[j]),control=float(control[j]),restore=float(clean_m[j]),
                edit_token=int(et[j]),control_token=int(ct[j]),restore_token=int(clean[j].argmax()),
                dose=float(dose[j]),control_dose=float(cd[j]),matched=bool(dose[j]>=.01 and .9<=float(cd[j])/float(dose[j])<=1.1),
                native=float(clean_m[j]-edit[j]),net=float(control[j]-edit[j]),gradient=float(first_order[j]))
    d=delta['GU']
    norm=d.norm(dim=-1)
    minimum=t.minimum(norm,norm[other])
    scale=minimum/norm.clamp_min(1e-12)
    ds=d*scale[:,None]
    for label,direction in [('own',ds),('other',ds[other])]:
        y=(r.float()+direction).to(r.dtype)
        actual=y.float()-r.float()
        ctrl=source.rotated(r,actual)
        m,_=readouts(y)
        c,_=readouts(ctrl)
        mag=actual.norm(dim=-1)
        cmag=(ctrl.float()-r.float()).norm(dim=-1)
        for j,q in enumerate(qs):
            match=minimum[j]>=.01 and .9<=float(mag[j]/minimum[j])<=1.1 and .9<=float(cmag[j]/mag[j])<=1.1
            records[q['case_id']].setdefault('crossed',{})[label]=dict(writer=qs[j if label=='own' else j^2]['case_id'],
                target_dose=float(minimum[j]),dose=float(mag[j]),control_dose=float(cmag[j]),matched=bool(match),
                edit=float(m[j]),control=float(c[j]),native=float(clean_m[j]-m[j]),net=float(c[j]-m[j]))
    path=f'write-{index:03d}.npz'
    np.savez_compressed(work/path,case_ids=[q['case_id'] for q in qs],gradient=cross.cpu(grad),
                        **{key:cross.cpu(d) for key,d in delta.items()})
    return path


def conclude(rows):
    panels={}
    for frame in FRAMES:
        for c in '蓝黄':
            rs=[r for r in rows if r['split']==frame and r['target']==c]
            valid=[r for r in rs if r['effects']['GU']['matched']]
            summary=dict(n=len(valid),boundary=sum(r['boundary'] for r in rs),flips=sum(r['effects']['GU']['edit_token']!=r['actual_token_id'] for r in rs))
            if len(valid)>=24:
                truth=np.array([r['effects']['GU']['native'] for r in valid])
                loss={k:(truth-np.array([r['forecasts'][k] for r in valid]))**2 for k in ('product','additive','mean')}
                gain={k:previous.interval(loss[k]-loss['product'],8) for k in ('additive','mean')}
                mse={k:float(v.mean()) for k,v in loss.items()}
                summary.update(native=float(truth.mean()),ci=previous.interval(truth,12),mse=mse,gain_ci=gain,
                    predictive_pass=all(gain[k][0]>0 and mse['product']<=.98*mse[k] for k in gain),
                    gradient_mse=float(np.mean([(r['effects']['GU']['gradient']-r['effects']['GU']['native'])**2 for r in valid])),
                    worst=max(valid,key=lambda r:abs(r['forecasts']['product']-r['effects']['GU']['native']))['case_id'])
            summary['arms']={}
            for k in ('G','U','GU'):
                vals=[r['effects'][k]['net'] for r in rs if r['effects'][k]['matched']]
                summary['arms'][k]=dict(n=len(vals),net=float(np.mean(vals)) if vals else None)
            panels[frame+c]=summary
    crossed={}
    for c in '蓝黄':
        a,b=[{r['family_id']:r for r in rows if r['split']==f and r['target']==c} for f in FRAMES]
        values=[]
        for family in sorted(a.keys()&b.keys()):
            pair=[a[family],b[family]]
            if not all(r['effects']['GU']['matched'] and all(x['matched'] for x in r['crossed'].values()) for r in pair):
                continue
            aa,ab,bb,ba=[r['crossed'][k]['net'] for r in pair for k in ('own','other')]
            w=((aa-ab)+(ba-bb))/2
            h=((aa-ba)+(ab-bb))/2
            values.append([aa,bb,w,h])
        cell={'matched_families':len(values),'reversal':False}
        if len(values)>=24:
            aa,bb,w,h=np.array(values).T
            def opposite(x,y):
                return (x[0]>=.10 and y[0]<=-.10 and x[1][0]>0 and y[1][1]<0) or (x[0]<=-.10 and y[0]>=.10 and x[1][1]<0 and y[1][0]>0)
            native=[(panels[f+c]['native'],panels[f+c]['ci']) for f in FRAMES]
            diag=[(float(v.mean()),previous.interval(v,12)) for v in (aa,bb)]
            # Compare magnitudes of family-mean writer and reader contributions.
            ix=np.random.default_rng(SEED).integers(len(w),size=(40000,len(w)))
            mag=np.abs(w[ix].mean(axis=1))-np.abs(h[ix].mean(axis=1))
            diff=np.quantile(mag,[.025/12,1-.025/12]).tolist()
            reversal=bool(opposite(*native) and opposite(*diag))
            cell.update(reversal=reversal,native_reversal=bool(opposite(*native)),normalized=diag,writer=float(w.mean()),reader=float(h.mean()),
                        magnitude_difference_ci=diff,dominant=('write' if diff[0]>0 else 'read' if diff[1]<0 else 'unresolved') if reversal else None)
        crossed[c]=cell
    return dict(panels=panels,crossed=crossed,forecast_pass=all(s.get('predictive_pass',False) for s in panels.values()),
                boundary_pass=all(s['boundary']>=24 for s in panels.values()))


def collect():
    from shared.dist_protocol.mechanism_trace import GpuLease
    from kv_bf_q14 import Engine
    qfile=Path(os.environ['AI2050_TEST_QUESTIONS'])
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,pf,review=[cross.read(qfile.parent/n) for n in ('protocol.json','preflight.json','review.json')]
    run=review.get('server_run_id')
    rules=plan['analysis']['selection']
    if (not run or not pf.get('preflight_id') or pf['plan_sha256']!=digest(plan)
            or rules['source_files']!=versions() or rules['receipt']!=parent()[0]['receipt']
            or file_sha(qfile)!=plan['dataset']['questions_file_sha256']):
        raise ValueError('Freeze, registration or lineage mismatch')
    checked_dir(work,2*2**30,operation='蓝黄跨问法实测')
    source.prior.checked_model_snapshot()
    qs=cross.lines(qfile)
    report=dict(run_id=run,state='behavior',behavior={})
    records={}
    artifacts=[dict(path='scripts.zip',role='script',retention='core')]
    with ZipFile(work/'scripts.zip','x',compression=ZIP_DEFLATED) as z:
        for path in versions():
            z.write(ROOT/path,path)
    def flush():
        save(work/'conclusion.json',report)
        source.prior.jsonl(work/'case_results.jsonl',records.values())
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    flush()
    with GpuLease():
        model=Engine()
        try:
            with model.t.no_grad():
                for frame in FRAMES:
                    group=[q for q in qs if q['frame']==frame]
                    measured,gate=cross.behavior(model,group,run)
                    keys={(r['length'],r['early'],r['target']) for r in measured}
                    rates={str(key):float(np.mean([r['free_correct'] for r in measured if
                           (r['length'],r['early'],r['target'])==key])) for key in sorted(keys)}
                    gate.update(target_cells=rates,passed=bool(gate['passed'] and len(keys)==8 and min(rates.values())>=.75))
                    report['behavior'][frame]=gate
                    records.update({r['case_id']:r for r in measured})
                    flush()
                if not all(g['passed'] for g in report['behavior'].values()):
                    for r in records.values():
                        r['missing']='两种问法的联合行为门未通过，未采集干预原场'
                    report['state']='behavior_gate_failed'
                    flush()
                    return
                report['state']='predictions'
                flush()
                pred=forecasts(model,qs,work,rules['coefficients'],artifacts)
                if set(pred)!=set(records):
                    raise ValueError('Forecast case identity mismatch')
                report.update(state='interventions',forecast_sha256=file_sha(work/'forecasts.json'))
                flush()
                print('Sealed predictions',len(pred),report['forecast_sha256'],flush=True)
                start=time.monotonic()
                with model.block(39) as layer:
                    for i,panel in enumerate(batched(qs,4)):
                        name=measure(model,layer,panel,work,i,records,pred)
                        artifacts.append(dict(path=name,role='native_field',retention='important'))
                        source.prior.progress('native B39 writer/reader crossover',i+1,len(qs)//4,start,model)
                        flush()
                report.update(state='completed',**conclude(list(records.values())))
                flush()
        finally:
            model.close()


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        collect()
    else:
        raise SystemExit('expected prepare or collect')
