"""Output-blind BF16 dose calibration on archived B39 terminal write vectors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5')]
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from long_color_binding import MODEL, checked_model_snapshot

SCRIPT=ROOT/'tests/gpt5/b39_dose_crossover.py'
OUT=SCRIPT.parent/'result/b39_dose_crossover_calibration_v1'
SOURCE=OUT.parent/'routine-work/run-rg0z25pl'
PARENT='routine-run-rg0z25pl-1795688221609829500'
RECEIPT='8f22279ab196313a1786767c2dcf24e48f8d7e9ba5112278e31da76c7895e7fd'
UNITS=[8578,720,6346,16269]
FRAMES=('lookup','report')
METHOD='b39-common-bf16-dose.v1'
SCALES=np.arange(24,57,dtype=float)/40
TARGETS=[1.,.95,.90,.85,.80]
EPS=.10
COS=.90
RULES=dict(parent=PARENT,receipt=RECEIPT,units=UNITS,frames=list(FRAMES),
    exposure='Secondary analysis on an opened cohort of 32 families (128 prompts). Original diagonal directions, 7/6 coverage and source results known. No new independent language material.',
    halves='Within each (early/late, standard/extended) stratum sort family IDs, alternate into two locked 16-family folds before any computation. Same algorithm for both; no fitting. Minimum 24/32 overall and 12/16 in each half per target.',
    projection='For ideal vector v find change per coordinate attainable exactly on both BF16 backgrounds. Test zero and native displacement from rounding r_j+v on each background. Keep the common candidate nearest v (strict improvement, fixed order zero, lookup, report). Fixed 33 nominal scales 0.600..1.400 step .025 times minimum native dose/direction norm. No reads of logits in geometry.',
    control='Apply fixed roll by 137 and alternating signs to each actual edit. Same common-lattice projection and 33 scales for control. Edit to original direction and control to intended rotation cosine >=.90. Absolute cosine(edit,control)<=.10. Require bit-equal applied displacement at both readers in FP32 for both edit and control.',
    dose='Common dose T tested in descending order [1,.95,.90,.85,.80] times smaller native GU norm. T>=.01; both edits and both controls within 10% of T. Each control/edit in [.9,1.1]. Largest/smallest of all four actual doses <=1.10. Choose first attainable T, then best combination by lowest max relative dose error, highest minimum directional cosine, closest nominal scales, then deterministic indices. Save search failures, scalars and selected vectors.',
    replay='Before opening new output contrasts require native snapshot identity, restored baseline and unscaled GU edit and rotation for ALL cases with exact full-vocab first token and recorded margin within 1e-5. Use original batch of 4, final RMSNorm and full BF16 lm_head on CUDA; load only these two tensors. Within each accepted cell check measured dose and direction again on CUDA.',
    test='Only eligible colors receive constructed readout scores after all geometry is sealed. N=clean margin minus edit margin, C=clean minus rotation, E=N-C. W=((AA-AB)+(BA-BB))/2, R=((AA-BA)+(AB-BB))/2, indices reader then writer. Report paired W,R,W+R,interaction AA-AB-BA+BB for raw and net. In both original/all and eligible native cohorts, and calibrated raw and net diagonals, require opposite means >=.10 in magnitude and zero-excluding corrected family-bootstrap intervals. Report dominant only if |mean W|-|mean R| CI shares strict sign on raw and net and both fold point comparisons agree. 40000 draws, seed 312601, Bonferroni 20. No first-token switching inference.',
    boundaries='Calibrated vectors are constructed, not outgoing natural neuron activations. Differences apply to final norm/head for these archived writes. No statement on selection upstream or semantic uniqueness.')


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def freeze():
    checked_dir(OUT,256*2**20,operation='蓝黄等剂量二次分析')
    if PARENT not in {r['id'] for r in read(OUT/'query.json')['items']}:
        raise ValueError('Server query does not identify source')
    old=read(SOURCE/'protocol.json')
    plan=old|dict(title='蓝黄四单元的 BF16 共同可达写入与读出背景',objective='同剂量、同方向地交换实际写入和读出背景，检验哪一侧解释问法分差。',
        principle='复用已归档末端残差和写入向量，只看几何冻结构造状态，再复算原输出、开放符合条件的四格分差。',
        hypothesis='产物可在两种问法达到共同、方向保真的实际写入；在符合门槛的色别上，写入或读出背景可解释归一化的反转。',
        alternatives='BF16 可达位移、旋转对照、输出背景与写入交互、样本不足或既有方向在配平后消失。',
        criteria=RULES['dose']+' '+RULES['test'],analysis=dict(method_version=METHOD,selection=RULES,code_sha256=file_sha(SCRIPT),
        scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','native_field','results']),
        entrypoint_sha256=file_sha(SCRIPT),execution_args=['analyze'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(read(OUT/'plan.json'))!=digest(plan):
        raise ValueError('Frozen version already exists')
    save(OUT/'plan.json',plan)


def quant(x):
    return x.to(torch.bfloat16).float()


def displacement(r,v):
    return quant(r+v)-r


def common(backgrounds,v):
    a,b=backgrounds
    best=torch.zeros_like(v)
    for x,y in ((a,b),(b,a)):
        candidate=displacement(x,v)
        valid=(displacement(y,candidate)==candidate)&(displacement(x,candidate)==candidate)
        best=torch.where(valid&((candidate-v).abs()<(best-v).abs()),candidate,best)
    return best


def rotation(x):
    signs=1-2*(torch.arange(x.shape[-1],device=x.device)%2)
    return x.roll(137,dims=-1)*signs


def direction(a,b):
    return torch.nn.functional.cosine_similarity(a,b,dim=-1,eps=1e-12)


def candidates(backgrounds,d,minimum):
    scales=torch.tensor(SCALES,dtype=torch.float32)[:,None]
    edits=common(backgrounds,scales*(minimum/d.norm())*d)
    edit_cos=direction(edits,d)
    options=[]
    for i in range(len(edits)):
        y=edits[i]
        mag=float(y.norm())
        if mag<.01 or float(edit_cos[i])<COS:
            continue
        intended=rotation(y)
        ctrl=common(backgrounds,scales*intended)
        cmag=ctrl.norm(dim=-1)
        angle=direction(ctrl,intended)
        dot=direction(ctrl,y).abs()
        good=(cmag>=.01)&(cmag/mag>=1-EPS)&(cmag/mag<=1+EPS)&(angle>=COS)&(dot<=EPS)
        for j in torch.where(good)[0].tolist():
            options.append([i,j,mag,float(cmag[j]),float(edit_cos[i]),float(angle[j]),float(dot[j])])
    return np.array(options,dtype=float).reshape(-1,7),edits


def choose(first,second,minimum):
    if min(len(first),len(second))==0:
        return None,'至少一种写入缺少同时满足方向、旋转与剂量比的候选'
    for fraction in TARGETS:
        target=minimum*fraction
        options=[]
        for array in (first,second):
            keep=(np.abs(array[:,2:4]/target-1)<=EPS+1e-12).all(axis=1)
            options.append(array[keep])
        a,b=options
        best=None
        for x in a:
            lower=np.minimum(b[:,2:4].min(axis=1),x[2:4].min())
            upper=np.maximum(b[:,2:4].max(axis=1),x[2:4].max())
            possible=b[upper<=lower*(1+EPS)]
            if not len(possible):
                continue
            errors=np.maximum(np.abs(possible[:,2:4]/target-1).max(axis=1),np.abs(x[2:4]/target-1).max())
            cosine=np.minimum(possible[:,4:6].min(axis=1),x[4:6].min())
            scale_error=np.abs(SCALES[possible[:,:2].astype(int)]-1).sum(axis=1)+np.abs(SCALES[x[:2].astype(int)]-1).sum()
            n=np.lexsort((possible[:,1],possible[:,0],scale_error,-cosine,errors))[0]
            y=possible[n]
            score=(errors[n],-cosine[n],scale_error[n],x[0],x[1],y[0],y[1])
            if best is None or score<best[0]:
                best=(score,x,y)
        if best is not None:
            return (float(target),best[1:]),None
    return None,'给定剂量范围内两种写入及其对照没有共同达标的四格'


def load_source(proof):
    hashes={a['name']:a['sha256'] for a in proof['artifacts']}
    def checked(name):
        path=SOURCE/name
        if name not in hashes or file_sha(path)!=hashes[name]:
            raise ValueError('Source proof mismatch '+name)
        return path
    questions={q['case_id']:q for q in lines(checked('questions.jsonl'))}
    scored={r['case_id']:r for r in lines(checked('case_results.jsonl'))}
    summary=read(checked('conclusion.json'))
    if (set(scored)!=set(questions) or len(questions)!=128 or summary['state']!='completed' or summary['run_id']!=PARENT
            or not all(summary['behavior'][f]['passed'] for f in FRAMES) or read(checked('protocol.json'))['analysis']['selection']['units']!=UNITS):
        raise ValueError('Cohort identity mismatch')
    panels=[]
    seen=set()
    for i in range(32):
        clean=f'clean-{i:03d}.npz'
        with np.load(checked(clean),allow_pickle=False) as x,np.load(checked(f'write-{i:03d}.npz'),allow_pickle=False) as z:
            ids=x['case_ids'].tolist()
            base=torch.from_numpy(x['r'])
            d=torch.from_numpy(z['GU'])
            if (ids!=z['case_ids'].tolist() or len(set(ids))!=4 or seen.intersection(ids) or base.shape!=d.shape
                    or base.shape!=(4,5120) or not torch.isfinite(d).all() or not torch.equal(quant(base),base)):
                raise ValueError('Raw axes mismatch')
        qs=[questions[key] for key in ids]
        rs=[scored[key] for key in ids]
        if len({q['family_id'] for q in qs})!=1:
            raise ValueError('Mixed family')
        for j,(q,row) in enumerate(zip(qs,rs,strict=True)):
            if (row['run_id']!=PARENT or row['input']!=q['prompt'] or row['native_row']!=j or row['native_file']!=clean
                    or q['expected']!=row['target'] or q['frame']!=FRAMES[j//2] or q['expected']!=qs[j^2]['expected']
                    or row['crossed']['other']['writer']!=ids[j^2] or not row['effects']['GU']['matched']
                    or not np.isclose(float(d[j].norm()),row['effects']['GU']['dose'],rtol=1e-5)):
                raise ValueError('Host, writer or native dose identity mismatch')
        panels.append((qs,rs,base,d))
        seen.update(ids)
    if seen!=set(questions):
        raise ValueError('Incomplete cohort')
    return panels


def calibrate(panels,dest,roles):
    strata=defaultdict(list)
    for qs,*_ in panels:
        q=qs[0]
        strata[(q['length'],q['early'])].append(q['family_id'])
    folds={key:j%2 for group in strata.values() for j,key in enumerate(sorted(group))}
    if sorted(map(len,strata.values()))!=[8]*4 or len(folds)!=32:
        raise ValueError('Frozen stratum mismatch')
    records={}
    start=time.monotonic()
    for i,(qs,_,base,d) in enumerate(panels):
        family=qs[0]['family_id']
        vectors={}
        for j in range(2):
            ix=[j,j^2]
            bg=base[ix]
            minimum=min(float(d[k].norm()) for k in ix)
            options=[candidates(bg,d[k],minimum) for k in ix]
            result,reason=choose(options[0][0],options[1][0],minimum)
            for writer,k in enumerate(ix):
                q=qs[k]
                row=dict(case_id=q['case_id'],family_id=family,frame=q['frame'],target=q['expected'],fold=folds[family],
                    source_run=PARENT,source_row=k,position=q['token']['read'],token_id=q['token']['ids'][-1],
                    partner=qs[k^2]['case_id'],minimum=minimum,candidate_count=len(options[writer][0]),missing=reason)
                records[q['case_id']]=row
                if result is None:
                    continue
                target,pick=result
                choice=pick[writer]
                ie,ic=choice[:2].astype(int)
                edit=options[writer][1][ie]
                control=common(bg,rotation(edit)*float(SCALES[ic]))
                for v in (edit,control):
                    if not all(torch.equal(displacement(r,v),v) for r in bg):
                        raise ValueError('Common vector mismatch')
                row.update(target_dose=target,edit_scale=float(SCALES[ie]*minimum/d[k].norm()),
                    control_scale=float(SCALES[ic]),edit_dose=float(choice[2]),control_dose=float(choice[3]),
                    edit_cos=float(choice[4]),control_cos=float(choice[5]),edit_control_abs_cos=float(choice[6]),
                    vector_file=f'geometry-{i:03d}.npz')
                vectors[f'edit_{k}']=edit.numpy()
                vectors[f'control_{k}']=control.numpy()
        if vectors:
            name=f'geometry-{i:03d}.npz'
            np.savez_compressed(dest/name,case_ids=[q['case_id'] for q in qs],**vectors)
            roles[name]='native_field'
        if (i+1)%4==0:
            elapsed=time.monotonic()-start
            print('CPU dose geometry',i+1,'/32','elapsed',round(elapsed,1),'ETA',round(elapsed*(31-i)/(i+1),1),flush=True)
    save(dest/'geometry-seal.json',dict(rows=records,files={k:file_sha(dest/k) for k in roles if k.startswith('geometry-')}))
    roles['geometry-seal.json']='derived'
    return records


def terminal():
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    checked_model_snapshot()
    cfg=read(MODEL/'config.json')
    index=read(MODEL/'model.safetensors.index.json')['weight_map']
    def weight(name):
        with safe_open(MODEL/index[name],framework='pt',device='cpu',backend='pread') as src:
            w=src.get_tensor(name)
            if w.dtype!=torch.bfloat16:
                raise ValueError('Wrong precision in frozen snapshot')
            return w.cuda()
    norm=Qwen3RMSNorm(cfg['hidden_size'],eps=cfg['rms_norm_eps'])
    norm.load_state_dict({'weight':weight('model.norm.weight')},assign=True)
    head=weight('lm_head.weight')
    def evaluate(r,qs):
        z=torch.nn.functional.linear(norm(r.to(device='cuda',dtype=torch.bfloat16)),head).float().cpu().numpy()
        margins=[float(np.logaddexp.reduce(v[q['choices'][q['expected']]])-
                       np.logaddexp.reduce(v[q['choices'][next(k for k in q['choices'] if k!=q['expected'])]]))
                 for v,q in zip(z,qs,strict=True)]
        return np.array(margins),z.argmax(axis=1)
    return evaluate


def coverage(rows):
    out={}
    for c in '蓝黄':
        rs=[r for r in rows.values() if r['target']==c and r['frame']==FRAMES[0]]
        counts=[sum(r['fold']==f and r['missing'] is None for r in rs) for f in (0,1)]
        out[c]=dict(total=sum(counts),folds=counts,passed=sum(counts)>=24 and min(counts)>=12)
    return out


def replay(panels,records,dest,gate):
    from shared.dist_protocol.mechanism_trace import GpuLease
    native_pass=True
    max_error=0.
    with GpuLease(),torch.no_grad():
        eval_terminal=terminal()
        for qs,rs,base,d in panels:
            base,d=base.cuda(),d.cuda()
            for key,values in [('clean',base),('edit',base+d),('control',base+rotation(d))]:
                m,tokens=eval_terminal(values,qs)
                for j,src in enumerate(rs):
                    arm=src['effects']['GU']
                    expected,token=((src['clean'],src['actual_token_id']) if key=='clean' else (arm[key],arm[key+'_token']))
                    delta=abs(float(m[j])-expected)
                    max_error=max(delta,max_error)
                    ok=delta<=1e-5 and tokens[j]==token
                    native_pass=native_pass and bool(ok)
                    records[src['case_id']].setdefault('native_replay',{})[key]=dict(margin=float(m[j]),top1=int(tokens[j]),passed=bool(ok))
        if native_pass and any(x['passed'] for x in gate.values()):
            for i,(qs,rs,base,_) in enumerate(panels):
                base=base.cuda()
                keys=[q['case_id'] for q in qs]
                eligible=[gate[records[key]['target']]['passed'] and not records[key]['missing'] for key in keys]
                if not any(eligible):
                    continue
                name=f'geometry-{i:03d}.npz'
                with np.load(dest/name,allow_pickle=False) as z:
                    if z['case_ids'].tolist()!=keys:
                        raise ValueError('Sealed case identity changed')
                    for condition in ('own','other'):
                        for kind in ('edit','control'):
                            v=torch.zeros_like(base)
                            for j,ok in enumerate(eligible):
                                if not ok:
                                    continue
                                k=j if condition=='own' else j^2
                                change=torch.from_numpy(z[f'{kind}_{k}']).cuda()
                                writer=records[keys[k]]
                                if (not torch.equal(displacement(base[j],change),change) or
                                        not np.isclose(float(change.norm()),writer[kind+'_dose'],rtol=1e-5)):
                                    raise ValueError('Applied vector changed during readout')
                                v[j]=change
                            margins,_=eval_terminal(base+v,qs)
                            for j,ok in enumerate(eligible):
                                if ok:
                                    row=records[keys[j]]
                                    cell=row.setdefault('crossed',{}).setdefault(condition,{})
                                    cell[kind]=float(margins[j])
                        for j,ok in enumerate(eligible):
                            if ok:
                                row=records[keys[j]]
                                cell=row['crossed'][condition]
                                cell['N']=row['native_replay']['clean']['margin']-cell['edit']
                                cell['E']=cell['control']-cell['edit']
    return dict(passed=native_pass,max_margin_error=max_error,cases=len(records))


def stats(x):
    x=np.asarray(x,dtype=np.float64)
    indices=np.random.default_rng(312601).integers(len(x),size=(40000,len(x)))
    return dict(mean=float(x.mean()),ci=np.quantile(x[indices].mean(axis=1),[.025/20,1-.025/20]).tolist())


def opposite(a,b):
    return ((a['mean']>=.1 and a['ci'][0]>0 and b['mean']<=-.1 and b['ci'][1]<0)
            or (b['mean']>=.1 and b['ci'][0]>0 and a['mean']<=-.1 and a['ci'][1]<0))


def contrasts(pairs,metric):
    table=np.asarray([[a['crossed']['own'][metric],a['crossed']['other'][metric],
                      b['crossed']['other'][metric],b['crossed']['own'][metric]] for a,b in pairs])
    aa,ab,ba,bb=table.T
    w=(aa-ab+ba-bb)/2
    r=(aa-ba+ab-bb)/2
    np.testing.assert_allclose(w+r,aa-bb,atol=1e-7,rtol=0)
    ix=np.random.default_rng(312601).integers(len(w),size=(40000,len(w)))
    difference=abs(w[ix].mean(axis=1))-abs(r[ix].mean(axis=1))
    fold=np.asarray([a['fold'] for a,b in pairs])
    return dict(lookup=stats(aa),report=stats(bb),writer=stats(w),reader=stats(r),gap=stats(w+r),
                interaction=stats(aa-ab-ba+bb),dominance_ci=np.quantile(difference,[.025/20,1-.025/20]).tolist(),
                fold_dominance=[float(abs(w[fold==i].mean())-abs(r[fold==i].mean())) for i in (0,1)])


def score(records,gate,native):
    summary={}
    for c,x in gate.items():
        members=[r for r in records.values() if r['target']==c and r['frame']==FRAMES[0]]
        all_pairs=[(a,records[a['partner']]) for a in members]
        pairs=[(a,b) for a,b in all_pairs if not a['missing']]
        r=x|dict(dominant=None,failures=[a['case_id'] for a,b in all_pairs if a['missing']])
        for label,group in [('all',all_pairs),('eligible',pairs)]:
            if group:
                ds=[stats([p[j]['native_replay']['clean']['margin']-p[j]['native_replay']['edit']['margin'] for p in group]) for j in (0,1)]
                r['native_'+label]=dict(lookup=ds[0],report=ds[1],opposite=opposite(*ds))
        if x['passed'] and native['passed']:
            metrics={m:contrasts(pairs,m) for m in ('N','E')}
            r['metrics']=metrics
            r['reversal']=bool(r['native_all']['opposite'] and r['native_eligible']['opposite'] and
                               all(opposite(v['lookup'],v['report']) for v in metrics.values()))
            if r['reversal']:
                if all(v['dominance_ci'][0]>0 and min(v['fold_dominance'])>0 for v in metrics.values()):
                    r['dominant']='writer'
                elif all(v['dominance_ci'][1]<0 and max(v['fold_dominance'])<0 for v in metrics.values()):
                    r['dominant']='reader'
        summary[c]=r
    return summary


def analyze(token):
    plan=read(OUT/'plan.json')
    old=read(SOURCE/'protocol.json')
    if (plan['entrypoint_sha256']!=file_sha(SCRIPT) or plan['analysis']['selection']!=RULES or plan['acquisition']!=old['acquisition']):
        raise ValueError('Analysis no longer matches preregistration')
    cli=Client(token_file=token)
    proof=cli.request('/runs/'+PARENT+'/receipt?verify=true')
    if proof['receipt_sha256']!=RECEIPT or not proof['readback_verified'] or proof['plan_sha256']!=digest(old):
        raise ValueError('Source server proof mismatch')
    pf=cli.preflight(plan)
    save(OUT/'preflight.json',pf)
    if any(r['suggestion'] in ('already_running','reuse_results') for r in pf['matches']):
        raise ValueError('Existing analysis, inspect it before starting')
    rid='b39-dose-cross-'+digest(plan)[:22]
    save(OUT/'registration.json',cli.start(pf,rid,'analysis_only','在同一组已归档终端残差上，首次只凭实际 BF16 位移与方向寻找两个背景可精确共用的编辑和对照；先封存剂量再检验四格写入与读出。',PARENT))
    dest=checked_dir(OUT/rid,256*2**20,operation='写入共同剂量回执包')
    save(dest/'protocol.json',plan)
    save(dest/'source-receipt.json',proof)
    shutil.copyfile(SOURCE/'questions.jsonl',dest/'questions.jsonl')
    shutil.copyfile(SCRIPT,dest/'test.py')
    roles={'protocol.json':'protocol','source-receipt.json':'reproducibility','test.py':'script',
           'questions.jsonl':'questions','output.log':'log','conclusion.json':'results'}
    report=dict(run_id=rid,source_run=PARENT,source_receipt=RECEIPT,state='failed')
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log:
        from contextlib import redirect_stdout
        import traceback
        with redirect_stdout(log):
            try:
                torch.set_num_threads(1)
                print('Checking original material and native field hashes',flush=True)
                panels=load_source(proof)
                records=calibrate(panels,dest,roles)
                seal=file_sha(dest/'geometry-seal.json')
                gates=coverage(records)
                print('Sealed geometry',seal,gates,flush=True)
                replayed=replay(panels,records,dest,gates)
                report.update(state='completed',seal=seal,native_check=replayed,summary=score(records,gates,replayed),
                              evidence='retrospective; original science status unreviewed')
                for r in records.values():
                    r.update(run_id=rid,score_missing=(None if r.get('crossed') else r['missing'] or
                             ('原生重演未通过' if not replayed['passed'] else '本色覆盖不足')))
                (dest/'case_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records.values()),encoding='utf8')
                roles['case_results.jsonl']='case_results'
                print('Final',replayed,{k:(v['total'],v['dominant']) for k,v in report['summary'].items()},flush=True)
            except Exception as exc:
                report.update(state='failed',error=repr(exc))
                traceback.print_exc(file=log)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[
        dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in roles.items()]))
    rec=cli.submit(rid,dest/'archive-files.json',report['state'],json.dumps(report,ensure_ascii=False))
    if not rec['readback_verified'] or rec['plan_sha256']!=digest(plan):
        raise ValueError('Final readback mismatch')
    save(OUT/'closeout.json',dict(run=rid,source=PARENT,path=str(dest),receipt=rec['receipt_sha256'],state=report['state'],evidence=rec['evidence_status']))
    print(report['state'],rid,rec['receipt_sha256'],flush=True)
    if report['state']=='failed':
        raise RuntimeError(report['error'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('freeze','analyze'))
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    freeze() if args.mode=='freeze' else analyze(args.token_file)
