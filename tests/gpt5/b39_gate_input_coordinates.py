"""Cross-fit sparse input contributions to one native Qwen3-14B SwiGLU unit."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT/'tests/glm5'), str(ROOT)]
import b39_green_dose_origin as parent
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from long_color_binding import MODEL, SNAPSHOT, checked_model_snapshot, progress
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

OUT = ROOT/'tests/gpt5/result/b39_gate_input_coordinates_v1'
ENTRY = ROOT/'tests/gpt5/b39_gate_input_coordinates.py'
METHOD = 'b39-gate-input-coordinates.v1'
LOCK = 'af861cb66d00ec9f91ab85981483cd4ca6dfb66fca97fd7f5bf80e4443d4e04f'
FRAMES = ('station','form')
read, lines = parent.read, parent.lines


def freeze():
    checked_dir(OUT, 256*2**20, operation='冻结 B39 输入坐标')
    rules = read(OUT/'rules.json')
    proof = read(OUT/'source-receipt.json')
    if (digest(rules) != LOCK or proof['receipt_sha256'] != rules['receipt'] or not proof['readback_verified']
            or read(OUT/'latest-method.json')['total'] or not (OUT/'latest-unit.json').exists()):
        raise ValueError('Inspect rules, source proof and latest preflight')
    code = {p.name:file_sha(p) for p in [ENTRY, parent.ENTRY]}
    plan = read(parent.SOURCE/'protocol.json') | dict(
        title='B39 输入坐标对目标色门读入与竞争色值读入的配对预测',
        objective=rules['question'], principle=rules['features'], hypothesis='16 个冻结原生坐标可在两种问法上改善目标 G 差、竞争 U 差的预测。',
        alternatives='训练均值、条件匹配的随机坐标、主干分布于更多坐标，或各问法的变化范围不同。',
        criteria=rules['gate'], analysis=dict(method_version=METHOD, scoring_sha256=LOCK, code_sha256=digest(code),
            selection={**rules,'helpers':code}, required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY), execution_args=['analyze'])
    validate_plan(plan)
    path = OUT/'plan.json'
    if path.exists() and digest(read(path)) != digest(plan):
        raise ValueError('Conflicting frozen plan')
    save(path,plan)
    return plan


def projections():
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    checked_model_snapshot()
    keys = read(MODEL/'model.safetensors.index.json')['weight_map']
    def weight(name):
        key = 'model.layers.39.'+name+'.weight'
        with safe_open(MODEL/keys[key], framework='pt', device='cpu', backend='pread') as f:
            t = f.get_tensor(key)
            if t.dtype != torch.bfloat16:
                raise ValueError('Wrong native precision')
            return t.cuda()
    g,u = weight('mlp.gate_proj'),weight('mlp.up_proj')
    if g.shape != u.shape or tuple(g.shape)!=(17408,5120):
        raise ValueError('Unexpected native shape')
    norm = Qwen3RMSNorm(5120,eps=read(MODEL/'config.json')['rms_norm_eps'])
    norm.weight = torch.nn.Parameter(weight('post_attention_layernorm'),requires_grad=False)
    return norm,g,u


def native_fields(checked, questions, originals, unit_index, rows):
    t0=time.monotonic()
    with GpuLease(), torch.no_grad():
        progress('B39 原生输入读入复核',0,64,t0,SimpleNamespace(t=torch))
        norm,gate,up=projections()
        dense=gate.new_zeros((4,736,5120))
        weights=torch.stack((gate[16269],up[16269])).float().cpu().numpy()
        norms=[]
        for batch in range(64):
            name=f'clean-{batch:03d}.npz'
            with np.load(checked(name),allow_pickle=False) as obj:
                ids=obj['case_ids'].tolist()
                if len(ids)!=4 or len(set(ids))!=4:
                    raise ValueError('Invalid source batch')
                positions=[questions[k]['token']['read'] for k in ids]
                site=(torch.arange(4,device='cuda'),torch.tensor(positions,device='cuda'))
                dense[site]=torch.as_tensor(obj['post'],device='cuda').bfloat16()
                n=norm(dense)
                gu=np.stack([torch.nn.functional.linear(n,w)[site][:,16269].float().cpu().numpy() for w in (gate,up)],axis=1)
                raw=obj['gua'][:,:2,unit_index].copy()
                current=n[site].float().cpu().numpy()
            dot=current.astype(float)@weights.astype(float).T
            for j,key in enumerate(ids):
                q,s=questions[key],originals[key]
                if (s['native_file']!=name or s['native_row']!=j or s['input']!=q['prompt'] or s['run_id']!=parent.PARENT
                        or s['target']!=q['expected'] or s['family_id']!=q['family_id'] or not s['free_correct'] or s['missing']
                        or s['position']!=positions[j] or s['token_id']!=q['token']['ids'][positions[j]]
                        or not np.array_equal(raw[j],[s['unit']['G'],s['unit']['U']])):
                    raise ValueError('Original question, position, or unit identity mismatch')
                delta=dot[j]-raw[j]
                tolerance=parent.spacing(raw[j],delta)+1e-4
                rows.append(dict(case_id=key,source_run=parent.PARENT,family_id=q['family_id'],frame=q['frame'],
                    position=s['position'],token_id=s['token_id'],target=s['target'],rival=s['rival'],source_file=name,
                    native_row=j,field_row=len(rows),raw=raw[j].tolist(),replica=gu[j].tolist(),dot=dot[j].tolist(),
                    tolerance=tolerance.tolist(),native_ok=bool(np.array_equal(raw[j],gu[j])),
                    algebra_ok=bool(np.all(np.abs(delta)<=tolerance)),pair=None))
            norms.append(current)
            if (batch+1)%8==0:
                progress('B39 原生输入读入复核',batch+1,64,t0,SimpleNamespace(t=torch))
        return weights,np.concatenate(norms)


def pair_cases(rows,questions):
    halves=parent.make_halves(questions)
    by={}
    for r in rows:
        q=questions[r['case_id']]
        group=by.setdefault((q['family_id'],q['frame'],q['arm']),{})
        if q['palette'] in group:
            raise ValueError('Duplicate palette')
        group[q['palette']]=r
    pairs=[]
    for group in by.values():
        b,y=group['蓝绿'],group['黄绿']
        qb,qy=(questions[item['case_id']] for item in (b,y))
        changed=[i for i,(a,c) in enumerate(zip(qb['token']['ids'],qy['token']['ids'],strict=True)) if a!=c]
        j=qb['assigned'].index('蓝')
        if (changed != [qb['token']['slots'][j]] or changed != [qy['token']['slots'][j]]
                or qb['prompt'].replace('蓝','黄')!=qy['prompt'] or any(qb[k]!=qy[k] for k in ('target','labels','early','length'))
                or (b['position'],b['token_id'])!=(y['position'],y['token_id'])):
            raise ValueError('Pair changed outside the frozen source slot')
        kind='target' if b['target']=='蓝' else 'rival'
        if (b['target']+b['rival'],y['target']+y['rival']) != (('蓝绿','黄绿') if kind=='target' else ('绿蓝','绿黄')):
            raise ValueError('Colors changed the wrong role')
        pairs.append(dict(blue=b['field_row'],yellow=y['field_row'],family=b['family_id'],frame=b['frame'],kind=kind,half=halves[b['family_id']]))
    if len(pairs)!=128 or len(halves)!=32:
        raise ValueError('Incomplete pair panel')
    return pairs


def decile(x):
    order=np.argsort(x,kind='stable')
    bins=np.empty(len(x),dtype=int)
    bins[order]=10*np.arange(len(x))//len(x)
    return bins


def matched_sets(weights,dx,chosen,seed):
    cell=10*decile(abs(weights))+decile(np.sqrt(np.mean(dx**2,axis=0)))
    allowed=np.ones(len(weights),dtype=bool)
    allowed[chosen]=False
    random=np.random.default_rng(seed)
    output=np.empty((128,len(chosen)),dtype=int)
    for label in sorted(set(cell[chosen])):
        slots=np.flatnonzero(cell[chosen]==label)
        pool=np.flatnonzero(allowed & (cell==label))
        if len(pool)<len(slots):
            return None
        for row in output:
            row[slots]=random.choice(pool,len(slots),replace=False)
    return output


def compare(rows,pairs,inputs,weights):
    norms=inputs.astype(float)
    dx=np.stack([norms[p['blue']]-norms[p['yellow']] for p in pairs])
    du=np.stack([np.subtract(rows[p['blue']]['raw'],rows[p['yellow']]['raw']) for p in pairs])
    folds,panels={},{}
    for h,(kind,channel) in enumerate([('target',0),('rival',1)]):
        z=dx*weights[channel].astype(float)
        for fi,frame in enumerate(FRAMES):
            trials=[]
            for half in (0,1):
                fold=f'{kind}-{frame}-{half}'
                train=[i for i,p in enumerate(pairs) if p['kind']==kind and p['half']!=half and p['frame']!=frame]
                test=[i for i,p in enumerate(pairs) if p['kind']==kind and p['half']==half and p['frame']==frame]
                train_families={pairs[i]['family'] for i in train}
                if len(train)!=16 or len(test)!=16 or train_families & {pairs[i]['family'] for i in test}:
                    raise ValueError('Frozen family split mismatch')
                center=z[train].mean(0)
                order=np.argsort(-np.abs(center),kind='stable')
                selected=order[:16]; mean=float(du[train,channel].mean())
                controls=matched_sets(weights[channel],dx[train],selected,313402+h*4+2*fi+half)
                folds[fold]=dict(selected=selected.tolist(),secondary64=order[:64].tolist(),mean=mean,
                    train_families=sorted(train_families),controls=None if controls is None else controls.tolist())
                for i in test:
                    p=pairs[i];v=z[i]-center
                    y=float(du[i,channel])
                    random=None if controls is None else (mean+v[controls].sum(1)).tolist()
                    pred=float(mean+v[selected].sum())
                    term_sum=float(z[i,selected].sum())
                    q=dict(kind=kind,channel=['G','U'][channel],fold=fold,blue=rows[p['blue']]['case_id'],
                        yellow=rows[p['yellow']]['case_id'],true=y,both_true=du[i].tolist(),pred=pred,
                        pred64=float(mean+v[order[:64]].sum()),baseline=mean,selected=selected.tolist(),
                        term_sum=term_sum,total=float(z[i].sum()),remaining=float(z[i].sum()-term_sum),
                        abs_total=float(abs(z[i]).sum()),abs_selected=float(abs(z[i,selected]).sum()),
                        random=random,control_reason=None if controls is not None else '匹配坐标不足')
                    for index in (p['blue'],p['yellow']):
                        rows[index]['pair']=q
                    trials.append((p['family'],q))
            if len({fam for fam,_ in trials})!=32:
                raise ValueError('Wrong panel denominator')
            packet=dict(families=32,matched=sum(q['random'] is not None for _,q in trials))
            panels[kind+'-'+frame]=packet
            if packet['matched']!=32:
                packet.update(passed=False,missing='匹配随机组覆盖不足')
                continue
            yy=np.array([q['true'] for _,q in trials])
            errors={name:np.abs(np.array([q[name] for _,q in trials])-yy) for name in ('pred','baseline','pred64')}
            errors['random']=np.median(np.abs(np.array([q['random'] for _,q in trials])-yy[:,None]),axis=1)
            maes={k:float(v.mean()) for k,v in errors.items()}
            draws=np.random.default_rng(313403).integers(32,size=(40000,32))
            ci={k:np.quantile((errors[k]-errors['pred'])[draws].mean(1),[.025/8,1-.025/8]).tolist() for k in ('baseline','random')}
            packet.update(mae=maes,ci=ci,passed=all(maes['pred']<=.8*maes[k] and b[0]>0 for k,b in ci.items()),
                worse_than_mean=sum(bool(x) for x in errors['pred']>errors['baseline']),
                worst=trials[int(np.argmax(errors['pred']))][1]['blue'])
    return folds,panels


def run(cli):
    plan=read(OUT/'plan.json')
    if (plan!=freeze() or plan['acquisition']['model_snapshot']!=SNAPSHOT):
        raise ValueError('Code or frozen inputs changed')
    pf=cli.preflight(plan)
    save(OUT/'preflight.json',pf)
    if not any(m['run_id']==parent.PARENT and m['suggestion']=='reuse_acquisition' for m in pf['matches']):
        raise ValueError('Parent not reusable')
    if any(m['suggestion'] in ('reuse_results','already_running') for m in pf['matches']):
        raise ValueError('Exact duplicate or concurrent study')
    run_id='b39-input-coord-'+digest(plan)[:22]
    dest=checked_dir(OUT/run_id,256*2**20,operation='B39 输入坐标二次分析')
    proof=cli.request('/runs/'+parent.PARENT+'/receipt?verify=true')
    if proof['receipt_sha256']!=parent.PROOF or not proof['readback_verified']:
        raise ValueError('Source receipt mismatch')
    save(OUT/'registration.json',cli.start(pf,run_id,'analysis_only','在同一批原生残差上拆解门和值的逐坐标输入，控制权重和输入规模后进行跨问法预测。',parent.PARENT))
    known={v['name']:v['sha256'] for v in proof['artifacts']}
    def checked(name):
        p=parent.SOURCE/name
        if file_sha(p)!=known[name]:
            raise ValueError('Source file mismatch: '+name)
        return p
    report=dict(run_id=run_id,source_run=parent.PARENT,source_receipt=parent.PROOF,state='failed',evidence='retrospective_unreviewed')
    save(dest/'protocol.json',plan)
    save(dest/'source-receipt.json',proof)
    shutil.copyfile(ENTRY,dest/'test.py')
    shutil.copyfile(parent.ENTRY,dest/parent.ENTRY.name)
    roles={'test.py':'script',parent.ENTRY.name:'script','protocol.json':'protocol','source-receipt.json':'reproducibility',
           'conclusion.json':'results','output.log':'log','case_results.jsonl':'case_results'}
    rows=[]
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        try:
            print('核验父采集与原生计算',flush=True)
            shutil.copyfile(checked('questions.jsonl'),dest/'questions.jsonl');roles['questions.jsonl']='questions'
            questions={q['case_id']:q for q in lines(dest/'questions.jsonl')}
            originals={s['case_id']:s for s in lines(checked('case_results.jsonl'))}
            old=read(checked('protocol.json'))
            src_result=read(checked('conclusion.json'))
            if (old['acquisition']!=plan['acquisition'] or src_result['state']!='completed'
                    or not all(cell['passed'] for cell in src_result['behavior'].values())
                    or len(questions)!=256 or questions.keys()!=originals.keys()):
                raise ValueError('Source identity or gates differ')
            torch.set_num_threads(1)
            weights,inputs=native_fields(checked,questions,originals,old['analysis']['selection']['units'].index(16269),rows)
            if len({r['case_id'] for r in rows})!=256:
                raise ValueError('Duplicate or missing records')
            np.savez(dest/'coordinate-fields.npz',case_ids=[r['case_id'] for r in rows], normalized=inputs,weights=weights)
            roles['coordinate-fields.npz']='derived'
            report['native_ok']=sum(r['native_ok'] for r in rows);report['algebra_ok']=sum(r['algebra_ok'] for r in rows)
            report['max_dot_error']=np.abs(np.subtract([r['dot'] for r in rows],[r['raw'] for r in rows])).max(0).tolist()
            if report['native_ok']==report['algebra_ok']==256:
                folds,panels=compare(rows,pair_cases(rows,questions),inputs,weights)
                save(dest/'folds.json',folds);roles['folds.json']='evidence'
                report.update(panels=panels,science_state='cross_fit_complete')
            else:
                report.update(panels={},science_state='numeric_gate_failed')
            report['state']='completed'
        except Exception as exc:
            report['error']=repr(exc);traceback.print_exc(file=log)
    with (dest/'case_results.jsonl').open('w',encoding='utf8') as f:
        for r in rows:
            r['run_id']=run_id
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    report['cases']=len(rows)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[
        dict(path=n,role=v,retention='important' if n=='coordinate-fields.npz' else 'core') for n,v in roles.items()]))
    ack=cli.submit(run_id,dest/'archive-files.json',report['state'],json.dumps({k:v for k,v in report.items() if k in ('state','science_state','cases','run_id','source_run')}))
    if not ack['readback_verified'] or ack['plan_sha256']!=digest(plan):
        raise ValueError('Readback failed')
    save(OUT/'closeout.json',dict(run=run_id,path=str(dest),state=report['state'],artifacts=len(ack['artifacts']),
                                  receipt=ack['receipt_sha256'],source=parent.PARENT,evidence=ack['evidence_status']))
    print(report['state'],report.get('science_state'),run_id,flush=True)
    if report['state']=='failed':
        raise RuntimeError(report['error'])


def readback(cli):
    close=read(OUT/'closeout.json');dest=Path(close['path'])
    ack=cli.request('/runs/'+close['run']+'/receipt?verify=true')
    if ack['receipt_sha256']!=close['receipt'] or not ack['readback_verified']:
        raise ValueError('Receipt mismatch')
    filters=dict(decision='analysis_only',method=METHOD,target='B39/U16269')
    found=cli.request('/runs?'+urlencode(filters))
    if not any(r['id']==close['run'] for r in found['items']):
        raise ValueError('Required filters missed run')
    checked={}
    import hashlib
    for a in ack['artifacts']:
        if a['name'] not in ('case_results.jsonl','coordinate-fields.npz','folds.json'):continue
        with cli.http.open(Request(cli.base+'/api/test-archive/objects/'+a['sha256'],headers=cli.auth),timeout=60) as f:
            body=f.read(a['size']+1)
        if len(body)!=a['size'] or hashlib.sha256(body).hexdigest()!=a['sha256'] or file_sha(dest/a['name'])!=a['sha256']:
            raise ValueError('Formal object mismatch')
        checked[a['name']]=a['sha256']
    try:
        with cli.http.open(Request(cli.base+'/api/research/workspace/private/archives/phase3134-input-coordinates',headers=cli.auth),timeout=45) as f:status=f.status
    except HTTPError as exc:status=exc.code
    save(OUT/'center-readback.json',dict(receipt=close['receipt'],objects=checked,filters=filters,hits=found['total'],formal_status=status))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('freeze','analyze','readback'))
    p.add_argument('--token-file',type=Path)
    args=p.parse_args()
    if args.action=='freeze':
        print(digest(freeze()))
    else:
        (run if args.action=='analyze' else readback)(Client(token_file=args.token_file))
