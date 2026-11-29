"""Test within-prompt cancellation of G/U changes in four archived B39 units."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_dose_crossover as prior
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_unit_cancellation.py'
OUT=ENTRY.parent/'result/b39_unit_cancellation_v1'
SOURCE=prior.SOURCE
UNITS=prior.UNITS
METHOD='b39-native-gu-cancellation.v1'
RULES=dict(parent=prior.PARENT,receipt=prior.RECEIPT,units=UNITS,frames=prior.FRAMES,
    exposure='Retrospective on the 32 already exposed source families. Aggregate large U-blue/G-yellow and small GU known. No test on independent language data. No cross-reader substitution.',
    split='Within each length x early x queried-object index stratum, sort the four family IDs by sha256 of seed 312801 and ID. First two vs last two. Each half = 16 families balanced over eight strata. No training.',
    replay='128 exact original tokens/families. All four activation products at baseline and GU donor verified as native BF16. Repeat last B39 down projection with identical B=4, right pad=736, full saved mid and add post at the read site. Clean and three 5120-D displacements must be bit-identical to sources, first token equal and margin within 1e-5; all original controls matched. Stop positive conclusions on failure.',
    decomposition='In FP64 H=silu(G). Xg=(Hd-Hh)*Uh, Xu=Hh*(Ud-Uh), Xi=(Hd-Hh)*(Ud-Uh); sum equals Hd*Ud-Hh*Uh. Read actual BF16 down_proj columns. W(Xg+Xu) is additive reference, W(Xg+Xu+Xi) is product; measured group residual d is the original outcome. Track stage errors of native BF16 unit products vs continuous, native BF16 GEMM output vs column prediction, and residual addition. Norms of error terms are not additive.',
    gate='In each target and wording cell at least 24/32 and 12/16 per half must simultaneously have targeted single arm largest (U if blue, G if yellow), actual GU norm <=25% of that arm, positive additive direction cancellation -dot(WXi,W(Xg+Xu))/||W(Xg+Xu)||^2 >=.75, and continuous product write-error norm <=.25 times additive error. Report medians, failures, worst relative reconstruction and native residual error. Tiny denominator <1e-9 is indeterminate.',
    attribution='Per unit contribution to cancellation is -dot(W_i Xi_i,W(Xg+Xu))/||W(Xg+Xu)||^2. The large-arm drive is dot(W_i Xarm_i,WXarm)/||WXarm||^2. A specific native unit is dominant only if largest on both, share>=.50 on both, and its fixed mixed pairing (host H with donor U for blue, donor H with host U for yellow) has |H| and |U| >=3x their respective opposite and |mixed product| >=3x both native |activation|, on 24/32 and 12/half in ALL four cells. Preserve counterexamples and raw signs. This is attribution in native coordinates, not a new single-unit intervention.',
    output='Use same-case saved gradient wrt final residual. Forecast native margin loss by -grad dot projected continuous four-column write, compare product vs additive and zero on GU with no fitting. MSE improvement >=2% and lower paired family bootstrap improvement >0 for both comparisons in each of four cells, 40000 draws seed 312801 Bonferroni eight. Record actual-residual gradient error separately, and full true G/U/GU arm margins. Do not claim a first-token mechanism.')


def files():
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,prior.SCRIPT)}


def freeze():
    checked_dir(OUT,128*2**20,operation='B39 四单元门值抵消')
    if prior.PARENT not in {r['id'] for r in prior.read(OUT/'query.json')['items']}:
        raise ValueError('Previous run missing from dedup query')
    old=prior.read(SOURCE/'protocol.json')
    rules=RULES|dict(source_files=files())
    plan=old|dict(title='B39 蓝黄单换门或值的大写入为何在联合替换时缩小',objective='从四个原生门值乘积、输出权重列及实测残差分清单元内交互与舍入。',
        principle='在每题原背景重演三种原生操作；逐单元计算门、值、交互，经真实输出投影与已归档结果对齐。',
        hypothesis='单换制造的高门与大值搭配在自然两端均较弱；负向交互抵消加和预测，集中于可辨识单元。',
        alternatives='多单元间抵消、写入方向不同、下游读出或 BF16 舍入可能主导。',
        criteria=RULES['gate'],analysis=dict(method_version=METHOD,selection=rules,targets=[f'B39/U{i}' for i in UNITS],
        code_sha256=digest(files()),scoring_sha256=digest(rules),required_artifact_roles=['questions','case_results','native_field','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    path=OUT/'plan.json'
    if path.exists() and digest(prior.read(path))!=digest(plan):
        raise ValueError('Version already frozen')
    save(path,plan)


def folds(panels):
    strata=defaultdict(list)
    for qs,*_ in panels:
        q=qs[0]
        strata[(q['length'],q['early'],q['target'])].append(q['family_id'])
    if len(strata)!=8 or not all(len(set(s))==4 for s in strata.values()):
        raise ValueError('Unbalanced source family strata')
    return {f:i//2 for s in strata.values() for i,f in enumerate(sorted(s,key=lambda v:digest([312801,v])))}


def load_weight():
    from safetensors import safe_open
    key='model.layers.39.mlp.down_proj.weight'
    index=prior.read(prior.MODEL/'model.safetensors.index.json')['weight_map']
    with safe_open(prior.MODEL/index[key],framework='pt',device='cpu',backend='pread') as src:
        w=src.get_tensor(key).cuda()
    if w.shape!=(5120,17408) or w.dtype!=torch.bfloat16:
        raise ValueError('Wrong native output columns')
    return w


def values(x):
    return x.detach().cpu().numpy()


def measure_panel(panel,index,weight,terminal,fold):
    qs,rs,base,archived_gu=panel
    with np.load(SOURCE/f'clean-{index:03d}.npz',allow_pickle=False) as z:
        a,post,gua=[torch.from_numpy(z[k]).cuda().bfloat16() for k in ('mid','post','gua')]
    with np.load(SOURCE/f'write-{index:03d}.npz',allow_pickle=False) as z:
        actual={k:torch.from_numpy(z[k]).cuda().double() for k in ('G','U','GU')}
        grad=torch.from_numpy(z['gradient']).cuda().double()
    if not torch.equal(actual['GU'].cpu().float(),archived_gu):
        raise ValueError('Native group mismatch')
    base=base.cuda().bfloat16()
    ix=torch.arange(4,device='cuda')
    site=(ix,torch.tensor([q['token']['read'] for q in qs],device='cuda'))
    dense=a.new_zeros((4,736,a.shape[-1]))
    def down(mid):
        dense[site]=mid
        return F.linear(dense,weight)[site]
    lo=down(a)
    if not torch.equal(post+lo,base):
        raise ValueError('Clean residual mismatch')
    g,u,act=gua.unbind(1)
    if not torch.equal(F.silu(g)*u,act) or not torch.equal(a[:,UNITS],act):
        raise ValueError('Saved activation, gate or value indices mismatched')
    alt=ix^1
    h=F.silu(g.double())
    v=u.double()
    dh,dv=h[alt]-h,v[alt]-v
    xg,xu,xi=dh*v,h*dv,dh*dv
    x={'G':xg,'U':xu,'I':xi,'additive':xg+xu,'GU':xg+xu+xi}
    torch.testing.assert_close(x['GU'],h[alt]*v[alt]-h*v,rtol=1e-12,atol=1e-12)
    w=weight[:,UNITS].double().contiguous()
    y={k:vec@w.T for k,vec in x.items()}
    predictions={k:-(grad*vec).sum(-1) for k,vec in y.items()}
    den=y['additive'].square().sum(-1,keepdim=True)
    if torch.any(den<1e-18):
        raise ValueError('Additive vector indeterminate')
    cancel=-(y['additive']@w)*xi/den
    drive={k:(y[k]@w)*x[k]/y[k].square().sum(-1,keepdim=True).clamp_min(1e-18) for k in ('G','U')}
    middle={'G':F.silu(g[alt])*u,'U':F.silu(g)*u[alt],'GU':act[alt]}
    clean,top=terminal(base,qs)
    details=[{} for q in qs]
    for k,m in middle.items():
        mid=a.clone()
        mid[:,UNITS]=m
        projected=down(mid)
        native=post+projected
        d=native.double()-base.double()
        if not torch.equal(d,actual[k]):
            raise ValueError('Displacement mismatch in '+k)
        margins,tokens=terminal(native,qs)
        bf=(m.double()-act.double())@w.T
        pre=projected.double()-lo.double()
        for j,src in enumerate(rs):
            measure=src['effects'][k]
            if (not measure['matched'] or top[j]!=src['actual_token_id'] or abs(clean[j]-src['clean'])>1e-5
                    or tokens[j]!=measure['edit_token'] or abs(margins[j]-measure['edit'])>1e-5
                    or measure['restore']!=src['clean'] or measure['restore_token']!=src['actual_token_id']):
                raise ValueError('Native output identity mismatch')
            details[j][k]=dict(dose=float(d[j].norm()),margin_loss=float(clean[j]-margins[j]),projected_gradient=float(predictions[k][j]),
                native_gradient=float(-(grad[j]*d[j]).sum()),continuous_error=float((y[k][j]-d[j]).norm()),
                unit_rounding=float((bf[j]-y[k][j]).norm()),down_rounding=float((pre[j]-bf[j]).norm()),
                residual_rounding=float((d[j]-pre[j]).norm()))
    rows=[]
    for j,(q,src) in enumerate(zip(qs,rs,strict=True)):
        arm='U' if q['expected']=='蓝' else 'G'
        other='G' if arm=='U' else 'U'
        c=values(cancel[j]); driving=values(drive[arm][j])
        leader=int(c.argmax())
        single=details[j][arm]
        ratio=details[j]['GU']['dose']/max(single['dose'],1e-12)
        additive_error=float((y['additive'][j]-actual['GU'][j]).norm())
        product_error=details[j]['GU']['continuous_error']
        jj=j^1
        gate_index,value_index=(j,jj) if arm=='U' else (jj,j)
        source_h=values(h[gate_index]);other_h=values(h[gate_index^1])
        source_u=values(v[value_index]);other_u=values(v[value_index^1])
        natural_abs=np.maximum(np.abs(values(h[j]*v[j])),np.abs(values(h[jj]*v[jj])))
        pair=(np.abs(source_h)>=3*np.maximum(abs(other_h),1e-9))&(np.abs(source_u)>=3*np.maximum(abs(other_u),1e-9))&(
            np.abs(source_h*source_u)>=3*np.maximum(natural_abs,1e-9))
        passed=single['dose']>details[j][other]['dose'] and ratio<=.25 and c.sum()>=.75 and additive_error>=1e-9 and product_error<=.25*additive_error
        rows.append(dict(case_id=q['case_id'],family_id=q['family_id'],frame=q['frame'],target=q['expected'],fold=fold[q['family_id']],
            source_run=prior.PARENT,source_row=j,position=q['token']['read'],token_id=q['token']['ids'][-1],donor=qs[jj]['case_id'],
            arm=arm,arms=details[j],pass_case=bool(passed),ratio=ratio,additive_error=additive_error,additive_gradient=float(predictions['additive'][j]),
            cancel=c.tolist(),drive=driving.tolist(),mixed_pair=pair.tolist(),gate_effective=values(h[j]).tolist(),
            donor_gate_effective=values(h[jj]).tolist(),host_u=values(v[j]).tolist(),donor_u=values(v[jj]).tolist(),
            terms={k:values(x[k][j]).tolist() for k in ('G','U','I','GU')},leader=UNITS[leader],
            dominance=bool(passed and leader==int(driving.argmax()) and min(c[leader],driving[leader])>=.50 and pair[leader]),
            source_file=f'clean-{index:03d}.npz',missing=None))
    return rows


def qualified(rows,flag):
    return len(rows)==32 and sum(flag(r) for r in rows)>=24 and all(sum(flag(r) for r in rows if r['fold']==f)>=12 for f in (0,1))


def summarize(rows):
    result={}
    for f in prior.FRAMES:
        for color in '蓝黄':
            group=[r for r in rows if r['frame']==f and r['target']==color]
            if len({r['family_id'] for r in group})!=32 or any(sum(r['fold']==k for r in group)!=16 for k in (0,1)):
                raise ValueError('Cohort incomplete')
            good=[r for r in group if r['pass_case']]
            true=np.asarray([r['arms']['GU']['margin_loss'] for r in group])
            preds={kind:np.asarray([r['arms']['GU']['projected_gradient'] if kind=='product' else
                  r['additive_gradient'] if kind=='additive' else 0. for r in group]) for kind in ('product','additive','zero')}
            sq={k:(v-true)**2 for k,v in preds.items()}
            mse={k:float(v.mean()) for k,v in sq.items()}
            ix=np.random.default_rng(312801).integers(32,size=(40000,32))
            bounds={k:np.quantile((sq[k]-sq['product'])[ix].mean(1),[.025/8,1-.025/8]).tolist() for k in ('additive','zero')}
            dominant={str(unit):sum(r['dominance'] and r['leader']==unit for r in group) for unit in UNITS}
            rel=lambda r:r['arms']['GU']['continuous_error']/max(r['arms']['GU']['dose'],1e-12)
            worst=max(group,key=rel)
            result[f+color]=dict(n=len(group),mechanism_cases=len(good),fold_cases=[sum(r['fold']==i for r in good) for i in (0,1)],
                mechanism_pass=qualified(group,lambda r:r['pass_case']),dominance=dominant,
                dominant_units=[u for u in UNITS if qualified(group,lambda r:r['dominance'] and r['leader']==u)],
                median_joint_ratio=float(np.median([r['ratio'] for r in group])),median_cancel=float(np.median([sum(r['cancel']) for r in group])),
                median_rel_joint_error=float(np.median([rel(r) for r in group])),worst_case=worst['case_id'],worst_rel=rel(worst),
                mse=mse,gain_ci=bounds,output_pass=all(mse['product']<=.98*mse[k] and bounds[k][0]>0 for k in bounds),
                native_gradient_mse=float(np.mean([(r['arms']['GU']['native_gradient']-r['arms']['GU']['margin_loss'])**2 for r in group])),
                failed_cases=[r['case_id'] for r in group if not r['pass_case']])
    return dict(cells=result,mechanism_pass=all(v['mechanism_pass'] for v in result.values()),
                common_units=sorted(set.intersection(*(set(v['dominant_units']) for v in result.values()))),
                output_pass=all(v['output_pass'] for v in result.values()))


def analyze(token):
    from types import SimpleNamespace
    from shared.dist_protocol.mechanism_trace import GpuLease
    from long_color_binding import progress

    plan=prior.read(OUT/'plan.json')
    old=prior.read(SOURCE/'protocol.json')
    if (digest(plan['analysis']['selection'])!=digest(RULES|dict(source_files=files()))
            or plan['entrypoint_sha256']!=file_sha(ENTRY) or plan['acquisition']!=old['acquisition']):
        raise ValueError('Frozen plan or executable changed')
    client=Client(token_file=token)
    proof=client.request('/runs/'+prior.PARENT+'/receipt?verify=true')
    if (proof['receipt_sha256']!=prior.RECEIPT or not proof['readback_verified']
            or proof['plan_sha256']!=digest(old)):
        raise ValueError('Parent receipt differs')
    pf=client.preflight(plan)
    save(OUT/'preflight.json',pf)
    if (not any(r['run_id']==prior.PARENT and r['suggestion']=='reuse_acquisition' for r in pf['matches'])
            or any(r['suggestion'] in ('already_running','reuse_results') for r in pf['matches'])):
        raise ValueError('Inspect matching running/completed study or missing reusable parent')
    rid='b39-unit-cancel-'+digest(plan)[:22]
    dest=checked_dir(OUT/rid,128*2**20,operation='B39 单元交互归档')
    save(OUT/'registration.json',client.start(pf,rid,'analysis_only',
         '复用同题全场，首次逐单元比较门值交互、三处舍入以及真实写入，再独立核对目标分差。',prior.PARENT))
    roles={'protocol.json':'protocol','source-receipt.json':'reproducibility','test.py':'script',
           'b39_dose_crossover.py':'script','questions.jsonl':'questions','output.log':'log','conclusion.json':'results'}
    save(dest/'protocol.json',plan)
    save(dest/'source-receipt.json',proof)
    shutil.copyfile(SOURCE/'questions.jsonl',dest/'questions.jsonl')
    shutil.copyfile(ENTRY,dest/'test.py')
    shutil.copyfile(prior.SCRIPT,dest/prior.SCRIPT.name)
    report=dict(run_id=rid,source_run=prior.PARENT,source_receipt=prior.RECEIPT,state='failed',
                evidence='已暴露家族回顾性分解，来源及本轮科学审核待审')
    records=[]
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        try:
            started=time.monotonic()
            print('Checking original case files, snapshot, CUDA and family identities',flush=True)
            torch.set_num_threads(1)
            panels=prior.load_source(proof)
            halves=folds(panels)
            with GpuLease(),torch.no_grad():
                progress('归档与快照',0,len(panels),started,SimpleNamespace(t=torch))
                terminal=prior.terminal()
                weight=load_weight()
                np.savez_compressed(dest/'columns.npz',units=np.asarray(UNITS),columns=values(weight[:,UNITS].float()))
                roles['columns.npz']='native_field'
                with (dest/'case_results.jsonl').open('w',encoding='utf8',buffering=1) as out:
                    roles['case_results.jsonl']='case_results'
                    for i,panel in enumerate(panels):
                        for row in measure_panel(panel,i,weight,terminal,halves):
                            row['run_id']=rid
                            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                            records.append(row)
                        if (i+1)%4==0:
                            progress('原生重演与逐单元投影',i+1,len(panels),started,SimpleNamespace(t=torch))
            report.update(state='completed',summary=summarize(records),cases=len(records),families=len(halves),
                          native_replay_arms=3*len(records),columns_sha=file_sha(dest/'columns.npz'))
        except Exception as exc:
            report.update(state='failed',error=repr(exc),completed_cases=len(records))
            traceback.print_exc(file=log)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[
         dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in roles.items()]))
    receipt=client.submit(rid,dest/'archive-files.json',report['state'],json.dumps(report,ensure_ascii=False))
    if not receipt['readback_verified'] or receipt['plan_sha256']!=digest(plan):
        raise ValueError('Final receipt failed verification')
    save(OUT/'closeout.json',dict(run=rid,path=str(dest),source=prior.PARENT,receipt=receipt['receipt_sha256'],
                                 state=report['state'],evidence=receipt['evidence_status']))
    print(rid,report['state'],receipt['receipt_sha256'],flush=True)
    if report['state']=='failed':
        raise RuntimeError(report['error'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','analyze'])
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    freeze() if args.action=='freeze' else analyze(args.token_file)
