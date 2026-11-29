"""Prospective blue/yellow B39 single-unit and complement test in fresh badge archives."""
from functools import partial
from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_write_read_cross as old
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_single_transfer.py'
OUT=ENTRY.parent/'result/b39_single_transfer_v1'
SOURCE=old.source
UNITS=old.UNITS
FRAMES=('desk','ledger')
GROUPS={'single':[3],'rest':[0,1,2],'four':[0,1,2,3]}
PARENT='b39-unit-cancel-0165f50f14633f48f7570c'
RECEIPT='56805630b4ef783439a546e413f4b81ae0df41672ae1a079c51b2d47187c055b'
SEED=312901
RULES=dict(units=UNITS,groups=GROUPS,parent=PARENT,receipt=RECEIPT,frames=FRAMES,
    sample='32 new entity/background families x two new desk/ledger requests x balanced blue/yellow donors. Shared neutral inventory and Mandarin archive task; new texts and settings. Same family is the independent unit. No refitting.',
    behavior='Each frame: previously frozen paired margin, direction and paired first-token gate >=75% per length x early stratum (8 families each), and exact EOS-terminated greedy color within six tokens >=75% per target/stratum. Stop all edits on any failure. Baseline fields captured once on the behavior forward and retained as observations.',
    primary='For each frame and target, >=24/32 families and >=12/16 in both stratified halves must pass jointly. In U-only for blue and G-only for yellow: single write has cosine >=.90 to four and norm ratio [.75,1.25]; rest alone norm <=.25 of four; single GU norm <=.25 of its predicted large arm. Single large-arm edit exceeds its other single arm. Host/donor high |SiLU(G)| and high |U| in the mixed pairing both exceed opposite values by >=3x. Every involved control must be valid. No independent effect required for the small rest arm.',
    output='Predict sign of large-arm edit for single from prior cohort: infer sign from frozen 3128 cells before opening new family outputs. Forecast actual correct-versus-rival margin losses in single with frozen 3128 cell median four-unit large-arm loss; compare squared errors with zero, improvement >=2% and paired bootstrap lower bound >0 each cell, 40000 draws; Bonferroni 4. Separate causal concordance: per case net losses relative to rotation single and four have predicted sign, >=.25 in absolute value; abs(single-four)<=.25*abs(four), abs(rest)<=.25*abs(four). Same 24/32 and 12/half, retain all misses. Report GU margins separately. Do not infer group uniqueness outside four units.',
    controls='Exact full vocabulary clean and restored, same BF16 padded 4x736 GEMM. Exchange G, U or both with opposite-color same-wording natural donor, for single/rest/four. For each independently rotate actual residual difference at same token by prior signed shift 137. Measured control/edit norm [.90,1.10], edit >=.01. Store actual and control residuals, output margins, first tokens, strongest non-color at baseline and per intervention, plus non-color top1 change rate. No tuning control or dropping failed families.',
    boundary='Only count potential natural-first-word generalization if >=24 clean-correct boundary families per target/frame, closest non-answer is rival and margin (0,1]. Otherwise report observed flips only.',
    power='32 family pairs/cell, four strata and balanced halves. >=24/32 corresponds to one-sided binomial tail .00350 under independent p=.5 before split criteria. No calibrated power guarantee for unknown effects or universality.')


def versions():
    return old.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def material(tok):
    choices={c:[tok.encode(s,add_special_tokens=False) for s in (c,c+'色')] for c in '蓝黄'}
    assert all(len(ids)==1 for opts in choices.values() for ids in opts)
    choices={c:[v[0] for v in opts] for c,opts in choices.items()}
    assert len(set(choices['蓝']+choices['黄']))==4
    settings=['印刷间','借阅处','合唱团','展览馆','工艺社','票务处','工具房','修复室']
    rows=[]
    for i in range(32):
        fam=f'badge-handoff-{943200+i}'
        labels=[f'{prefix}-{943200+i}' for prefix in ('LT','HC','NV','RK')]
        target,early,length=i%2,(i//2)%2==0,('standard','extended')[i//4%2]
        notes=random.Random(SEED+i).sample(old.NOTES,len(old.NOTES))
        loc=settings[(i//8+i%8)%8]
        for frame in FRAMES:
            pair=[]
            for arm,assigned in enumerate(('蓝黄','黄蓝')):
                records=[f'交接号 {lab} 使用的名牌底色为「{c}」。' for lab,c in zip(labels,assigned+'黑白',strict=True)]
                ask=(f'值班台收到编号 {labels[target]}。请从交接簿抄出它的名牌底色，只写色名。' if frame=='desk'
                     else f'回填签领单：{labels[target]} 的名牌底色一栏应当填什么？仅填颜色。')
                k=4 if early else 9
                core=[loc+'名牌交接簿。',*notes[:k],records[3],records[0],notes[k],records[1],records[2]]
                for end in range(k+9,len(notes)+1):
                    user='\n'.join([*core,*notes[k+1:end],ask])
                    prompt=tok.apply_chat_template([dict(role='user',content=user)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
                    if len(enc['input_ids'])>=(480 if length=='standard' else 665):
                        break
                ids=enc['input_ids']
                if not (480 if length=='standard' else 665)<=len(ids)<=SOURCE.PAD-6:
                    raise ValueError('Frozen length bucket not attained')
                reg=old.spans(enc['offset_mapping'],prompt,dict(record0=records[0],record1=records[1]))
                slots=[next(j for j,(a,b) in enumerate(enc['offset_mapping']) if a<=prompt.index(records[n])+records[n].index(c)<b) for n,c in enumerate(assigned)]
                pair.append(dict(case_id=f'{fam}-{frame}-{arm}',family_id=fam,frame=frame,split=frame,arm=arm,length=length,
                                 early=early,target=target,expected=assigned[target],assigned=list(assigned),labels=labels,palette='蓝黄',
                                 prompt=prompt,input=user,choices=choices,setting=loc,token=dict(ids=ids,read=len(ids)-1,slots=slots,regions=reg)))
            old.validate_pair(pair)
            rows.extend(pair)
    return rows


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='B39 单元独立验证')
    if not all((OUT/f'query-{n}.json').is_file() for n in ('unit','pair','red','history')):
        raise ValueError('Server dedup required')
    parent=old.cross.read(OUT/'parent-receipt.json')
    if PARENT not in {r['id'] for r in old.cross.read(OUT/'query-unit.json')['items']} or parent['receipt_sha256']!=RECEIPT:
        raise ValueError('Parent identity mismatch')
    source=OUT.parent/'b39_unit_cancellation_v1'/PARENT/'case_results.jsonl'
    if file_sha(source)!=next(a['sha256'] for a in parent['artifacts'] if a['name']==source.name):
        raise ValueError('Parent cases changed')
    past=old.cross.lines(source)
    forecasts={f+c:float(np.median([r['arms'][r['arm']]['margin_loss'] for r in past if r['frame']==p and r['target']==c]))
               for f,p in zip(FRAMES,old.FRAMES,strict=True) for c in '蓝黄'}
    qs=material(AutoTokenizer.from_pretrained(SOURCE.prior.MODEL,local_files_only=True))
    older=old.cross.lines(old.OUT/'questions.jsonl')
    if ({q['prompt'] for q in qs}&{q['prompt'] for q in older} or len({q['prompt'] for q in qs})!=128 or
            len({q['family_id'] for q in qs})!=32 or not all(forecasts.values())):
        raise ValueError('New material or signed prior forecasts ambiguous')
    path=OUT/'questions.jsonl'
    if path.exists() and old.cross.lines(path)!=qs:
        raise ValueError('Question set already frozen')
    SOURCE.prior.jsonl(path,qs)
    sha=file_sha(path); code=versions()
    prior=old.cross.read(old.OUT/'plan.json')
    rules=RULES|dict(source_files=code,forecasts=forecasts)
    plan=prior|dict(title='独立名牌交接家族中 B39 第 16269 单元与其余三者的蓝黄门值干预',
        objective='检验未见家族与问法上单元 16269 是否足以重现四单元的大单换效应，其余三者是否较弱。',
        principle='冻结四单元及蓝黄搭配和分差预报，逐题自由生成过门后，分别对一个、三个和四个单元做原生编辑、等幅对照和恢复。',
        hypothesis='先前发现的门与值交叉搭配在登记名牌任务中复现，单元 16269 重现大写入及有方向的分差。',
        alternatives='旧句式特有、其余单元或读出主导，BF16 舍入或控制欠配，方向只对部分问题成立。',criteria=RULES['primary']+' '+RULES['output'],
        dataset=dict(id='badge-handoff-blue-yellow',revision='1',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
                     split_manifest_sha256=digest([(q['case_id'],q['family_id']) for q in qs]),exposure=RULES['sample']),
        acquisition=prior['acquisition']|dict(seed=SEED,inputs_sha256=digest([q['token']['ids'] for q in qs]),questions_file_sha256=sha,
            code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=[f'B39/U{u}' for u in UNITS],readouts=['last prompt token'],boundary='native G,U,A, pre final norm; observed residual write and rotated control, four-column interventions')),
        analysis=prior['analysis']|dict(method_version='b39-single-transfer.v1',selection=rules,scoring_sha256=digest(rules),code_sha256=digest(code)),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(old.cross.read(OUT/'plan.json'))!=digest(plan):
        raise ValueError('Frozen protocol differs')
    save(OUT/'plan.json',plan)
    print('Frozen',len(qs),digest(plan),forecasts,flush=True)


def context():
    path=Path(os.environ['AI2050_TEST_QUESTIONS'])
    work=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='B39 单元复现')
    review,pf,plan=[old.cross.read(path.parent/n) for n in ('review.json','preflight.json','protocol.json')]
    if (pf['plan_sha256']!=digest(plan) or plan['analysis']['selection']['source_files']!=versions()
            or file_sha(path)!=plan['dataset']['questions_file_sha256'] or not review['server_run_id']):
        raise ValueError('Run identity changed')
    return work,old.cross.lines(path),plan['analysis']['selection'],review['server_run_id']


def strata_folds(qs):
    from collections import defaultdict
    groups=defaultdict(set)
    for q in qs:
        groups[q['length'],q['early'],q['target']].add(q['family_id'])
    assert len(groups)==8 and all(len(f)==4 for f in groups.values())
    return {name:k//2 for families in groups.values() for k,name in enumerate(sorted(families,key=lambda name:digest([SEED,name])))}


def inspect_family(model,layer,qs,work,i,records,rules):
    t=model.t
    with np.load(work/f'clean-{i:03d}.npz',allow_pickle=False) as z:
        if z['case_ids'].tolist()!=[q['case_id'] for q in qs]:
            raise ValueError('Family and raw shard differ')
        mid,post,base,gua=[t.from_numpy(z[k]).cuda().bfloat16() for k in ('mid','post','r','gua')]
        original=z['logits'].copy()
    site=(t.arange(4,device='cuda'),t.tensor([q['token']['read'] for q in qs],device='cuda'))
    donor=site[0]^1
    dense=mid.new_zeros((4,SOURCE.PAD,mid.shape[-1]))
    def write(a):
        dense[site]=a
        return post+layer.mlp.down_proj(dense)[site]
    def logits(x):
        return old.cross.cpu(model.logits(x))
    z=logits(base)
    if not t.equal(write(mid),base) or not np.array_equal(z,original):
        raise ValueError('Baseline full vocabulary or residual mismatch')
    g,u,a=gua.unbind(1)
    hh=layer.mlp.act_fn(g)
    if not t.equal(a,hh*u) or not t.equal(a,mid[:,UNITS]):
        raise ValueError('Native four units differ')
    clean=SOURCE.get_margins(z,qs)
    sz=1e-9
    for j,q in enumerate(qs):
        r=records[q['case_id']]
        if int(z[j].argmax())!=r['actual_token_id'] or abs(clean[j]-r['signed_margin'])>1e-5:
            raise ValueError('Behavior and replay disagree')
        rival=next(c for c in '蓝黄' if c!=q['expected'])
        outside=z[j].copy();outside[q['choices'][q['expected']]]=-np.inf
        r['boundary']=bool(r['correct_first_token'] and outside.argmax() in q['choices'][rival] and 0<clean[j]<=1)
        all_colors=q['choices']['蓝']+q['choices']['黄']
        outside[all_colors]=-np.inf
        r['base_noncolor']=int(outside.argmax())
        gi,ui=(j,j^1) if q['expected']=='蓝' else (j^1,j)
        r['high_pair']=bool(abs(float(hh[gi,3]))>=3*max(abs(float(hh[gi^1,3])),sz) and
                            abs(float(u[ui,3]))>=3*max(abs(float(u[ui^1,3])),sz))
        r.update(clean=float(clean[j]),native_file=f'clean-{i:03d}.npz',native_row=j,position=q['token']['read'],
                 token_id=q['token']['ids'][-1],donor=qs[j^1]['case_id'],missing=None)
    raw={}
    for group,idx in GROUPS.items():
        subset=[UNITS[k] for k in idx]
        for arm,mixed in [('G',hh[donor]*u),('U',hh*u[donor]),('GU',a[donor])]:
            key=group+'_'+arm
            edited=mid.clone()
            edited[:,subset]=mixed[:,idx]
            y=write(edited)
            dy=y.float()-base.float()
            ctrl=SOURCE.rotated(base,dy)
            dc=ctrl.float()-base.float()
            raw[key]=old.cross.cpu(dy)
            raw['control_'+key]=old.cross.cpu(dc)
            ze,zc=logits(y),logits(ctrl)
            margins,cm=SOURCE.get_margins(ze,qs),SOURCE.get_margins(zc,qs)
            edited[:,subset]=mid[:,subset]
            restored=write(edited)
            if not t.equal(restored,base) or not np.array_equal(logits(restored),original):
                raise ValueError('Original residual or full-vocabulary restore failed')
            for j,q in enumerate(qs):
                r=records[q['case_id']]
                dose,control=float(dy[j].norm()),float(dc[j].norm())
                non=ze[j].copy();non[q['choices']['蓝']+q['choices']['黄']]=-np.inf
                r['effects'][key]=dict(dose=dose,control_dose=control,matched=bool(dose>=.01 and .9*dose<=control<=1.1*dose),
                    native=float(clean[j]-margins[j]),edit=float(margins[j]),control=float(cm[j]),net=float(cm[j]-margins[j]),
                    restore=float(clean[j]),edit_token=int(ze[j].argmax()),control_token=int(zc[j].argmax()),
                    restore_token=int(z[j].argmax()),edit_noncolor=int(non.argmax()))
    for j,q in enumerate(qs):
        r=records[q['case_id']]; arm='U' if q['expected']=='蓝' else 'G'; other='G' if arm=='U' else 'U'
        # Use double accumulation on the measured BF16 displacements.
        one,rest,full=[raw[k+'_'+arm][j].astype('float64') for k in GROUPS]
        norms=[np.linalg.norm(v) for v in (one,rest,full)]
        r['cosine']=float(np.dot(one,full)/max(norms[0]*norms[2],sz))
        r['single_four_ratio']=float(norms[0]/max(norms[2],sz));r['rest_four_ratio']=float(norms[1]/max(norms[2],sz))
        e=r['effects']
        ratio=e['single_GU']['dose']/max(e['single_'+arm]['dose'],sz)
        # Only the five contrasts invoked by the mechanism criterion require a matched control here.
        required=['single_'+arm,'four_'+arm,'rest_'+arm,'single_GU','single_'+other]
        matched=all(e[k]['matched'] for k in required)
        r['large_arm']=arm;r['joint_single_ratio']=ratio;r['control_gate']=matched
        r['structure_pass']=bool(matched and r['cosine']>=.9 and .75<=r['single_four_ratio']<=1.25
            and r['rest_four_ratio']<=.25 and ratio<=.25 and norms[0]>e['single_'+other]['dose'] and r['high_pair'])
        prediction=rules['forecasts'][q['frame']+q['expected']]
        net1,net3,net4=[e[k+'_'+arm]['net'] for k in GROUPS]
        r['forecast']=prediction
        r['output_pass']=bool(matched and min(net1*np.sign(prediction),net4*np.sign(prediction))>=.25
                            and abs(net1-net4)<=.25*abs(net4) and abs(net3)<=.25*abs(net4))
    filename=f'write-{i:03d}.npz'
    np.savez_compressed(work/filename,case_ids=[q['case_id'] for q in qs],**raw)
    return filename


def summarize(records):
    cells={}
    for frame in FRAMES:
        for c in '蓝黄':
            rows=[r for r in records if (r['frame'],r['target'])==(frame,c)]
            assert len(rows)==32 and all(sum(r['fold']==f for r in rows)==16 for f in (0,1))
            arm='U' if c=='蓝' else 'G'
            result={}
            for k in ('structure_pass','output_pass','control_gate'):
                n=[sum(r[k] for r in rows if r['fold']==f) for f in (0,1)]
                result[k]=dict(halves=n,total=sum(n),passed=min(n)>=12 and sum(n)>=24)
            y=np.array([r['effects']['single_'+arm]['native'] for r in rows])
            pred=rows[0]['forecast']; loss=(y-pred)**2; baseline=y*y
            samples=np.random.default_rng(SEED).integers(32,size=(40000,32))
            ci=np.quantile((baseline-loss)[samples].mean(1),[.025/4,1-.025/4])
            result['forecast']=dict(value=pred,mse=float(loss.mean()),zero=float(baseline.mean()),
                gain_ci=ci.tolist(),passed=bool(loss.mean()<=.98*baseline.mean() and ci[0]>0))
            result['median']={k:float(np.median([r[k] for r in rows])) for k in ('cosine','single_four_ratio','rest_four_ratio','joint_single_ratio')}
            result['arms']={k:dict(matched=sum(r['effects'][k]['matched'] for r in rows),
                net_median=float(np.median([r['effects'][k]['net'] for r in rows])),
                raw_median=float(np.median([r['effects'][k]['native'] for r in rows])),
                first_changed=sum(r['effects'][k]['edit_token']!=r['actual_token_id'] for r in rows),
                noncolor_changed=sum(r['effects'][k]['edit_noncolor']!=r['base_noncolor'] for r in rows)) for k in rows[0]['effects']}
            result.update(boundary=sum(r['boundary'] for r in rows),worst=rows[int(loss.argmax())]['case_id'],
                exceptions=[r['case_id'] for r in rows if not (r['structure_pass'] and r['output_pass'])])
            cells[frame+c]=result
    return cells


def worker():
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    work,qs,rules,run=context()
    folds=strata_folds(qs)
    report=dict(state='behavior',run_id=run,behavior={},units=UNITS,source_run=PARENT)
    records={}
    artifacts={'scripts.zip':'script'}
    def flush():
        save(work/'conclusion.json',report)
        SOURCE.prior.jsonl(work/'case_results.jsonl',records.values())
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[
            dict(path=n,role=role,retention='important' if role in ('native_field','derived') else 'core') for n,role in artifacts.items()]))
    flush()
    SOURCE.SOURCE=39
    SOURCE.prior.checked_model_snapshot()
    now=time.monotonic()
    with GpuLease():
        with patch('safetensors.safe_open',partial(safe_open,backend='pread')):
            model=Engine()
        try:
            with model.t.no_grad():
                for batch,chunk in enumerate(batched(qs,16)):
                    group=list(chunk)
                    key=f'behavior-{batch:02d}'
                    save(work/'active-batch.json',dict(key=key))
                    savepoint=work/(key+'.json')
                    if not savepoint.exists():
                        panels=SOURCE.panels_for(model,group,time.monotonic(),True)
                        results=[]; sealed={}
                        with model.block(39) as layer:
                            for j,p in enumerate(panels):
                                family=p['rows']; raw=old.last_layer(model,layer,p)
                                name=f'clean-{4*batch+j:03d}.npz'
                                tmp=work/(name+'.tmp.npz')
                                np.savez_compressed(tmp,case_ids=[q['case_id'] for q in family],logits=p['logits'],**raw)
                                tmp.replace(work/name)
                                sealed[name]=file_sha(work/name)
                                for q,z,m in zip(family,p['logits'],SOURCE.get_margins(p['logits'],family),strict=True):
                                    token=int(z.argmax())
                                    results.append(dict(case_id=q['case_id'],family_id=q['family_id'],input=q['prompt'],run_id=run,
                                        target=q['expected'],rival=next(c for c in '蓝黄' if c!=q['expected']),frame=q['frame'],fold=folds[q['family_id']],
                                        actual=model.tok.decode([token]),actual_token_id=token,signed_margin=float(m),
                                        correct_first_token=token in q['choices'][q['expected']],length=q['length'],early=q['early'],
                                        effects={},missing='等待全体行为门'))
                        del panels
                        SOURCE.generation(model,group,results,time.monotonic())
                        save(savepoint,dict(run=run,files=sealed,records=results))
                    point=old.cross.read(savepoint)
                    if point['run']!=run or [r['case_id'] for r in point['records']]!=[q['case_id'] for q in group]:
                        raise ValueError('Behavior checkpoint identity mismatch')
                    for name,sha in point['files'].items():
                        if file_sha(work/name)!=sha:
                            raise ValueError('Behavior checkpoint raw field hash differs')
                        artifacts[name]='native_field'
                    records.update({r['case_id']:r for r in point['records']})
                    flush()
                    SOURCE.prior.progress('新家族自然首词与自由输出',batch+1,8,now,model)
                for frame in FRAMES:
                    selected=[r for r in records.values() if r['frame']==frame]
                    gate=SOURCE.prior.gate(selected)
                    free={}
                    for length in ('standard','extended'):
                        for early in (True,False):
                            for target in '蓝黄':
                                cell=[r for r in selected if (r['length'],r['early'],r['target'])==(length,early,target)]
                                assert len(cell)==8
                                free[str((length,early,target))]=sum(int(r['free_correct']) for r in cell)
                    report['behavior'][frame]=dict(paired=gate,free=free,cell_n=8,
                        passed=bool(gate['passed'] and min(free.values())>=6))
                if not all(g['passed'] for g in report['behavior'].values()):
                    for i,q in enumerate(qs):
                        records[q['case_id']].update(native_file=f'clean-{i//4:03d}.npz',native_row=i%4,
                            token_id=q['token']['ids'][-1],position=q['token']['read'],missing='行为门未过，只有原生基线')
                    report['state']='behavior_gate_failed'
                    flush()
                    return
                report['state']='interventions'
                flush()
                with model.block(39) as layer:
                    for i,panel in enumerate(batched(qs,4)):
                        save(work/'active-batch.json',dict(key=f'edit-{i:03d}'))
                        name=inspect_family(model,layer,panel,work,i,records,rules)
                        artifacts[name]='native_field'
                        SOURCE.prior.progress('冻结单元、其余三者与四者原生对照',i+1,32,now,model)
                        flush()
                report.update(state='completed',cells=summarize(list(records.values())))
                flush()
        finally:
            model.close()


def collect():
    import subprocess
    work,_,_,run=context()
    with ZipFile(work/'scripts.zip','x',compression=ZIP_DEFLATED) as z:
        for name in versions():
            z.write(ROOT/name,name)
    save(work/'conclusion.json',dict(state='loading',run_id=run))
    exits={}
    while True:
        result=subprocess.run([sys.executable,'-B','-X','faulthandler','-u',str(ENTRY),'worker'])
        if result.returncode==0:
            return
        marker=work/'active-batch.json'
        key=old.cross.read(marker)['key'] if marker.exists() else 'startup'
        exits[key]=exits.get(key,0)+1
        save(work/'worker-exits.json',exits)
        if result.returncode&0xffffffff!=0xc0000005 or exits[key]>=3 or sum(exits.values())>=8:
            save(work/'failure.json',dict(run=run,step=key,exit_code=result.returncode))
            raise RuntimeError(f'Worker failed in {key}, preserving partial results: {result.returncode}')


if __name__=='__main__':
    {'freeze':freeze,'collect':collect,'worker':worker}[sys.argv[1]]()
