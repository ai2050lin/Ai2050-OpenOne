"""Resolve archived B39 blue/yellow margin shifts into token and vocabulary effects."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from long_color_binding import MODEL,checked_model_snapshot,progress
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_color_readout.py'
OUT=ENTRY.parent/'result/b39_color_readout_v1'
SOURCE=OUT.parent/'routine-work/run-xhfl1xp6'
PARENT='routine-run-xhfl1xp6-1795694090995829500'
RECEIPT='cb36a7bc24759768eb9b670d627dbbed81b2b314c5dfbdb0d64256899c94b59d'
METHOD='b39-color-vocabulary-readout.v1'
BASES=('raw','centered','logp')
FRAMES=('desk','ledger')
SEED=313001
RULES=dict(parent=PARENT,receipt=RECEIPT,units=[8578,720,6346,16269],frames=FRAMES,
    exposure='All 128 prompts / 32 prior families opened. Positive blue-vs-yellow net margin for blue U and yellow G and unchanged natural first-token known. No new independent prompts or fitting.',
    identity='Use original B=4 BF16 RMSNorm and lm_head on final residual r and the 9 observed editing and 9 rotation displacements. Require baseline full logits bitwise equal, applied displacement bitwise equal, all prior full-vocabulary top1 and correct-minus-rival margins within 1e-5 including control and restore. Recheck control doses; one original mismatched control retained, excluded from eligible comparisons. Numeric failure precludes scientific conclusions.',
    quantities='For B={蓝,蓝色}, Y={黄,黄色}, four exact one-token IDs, Lc=logsumexp(z over that group). State measures raw Lc, Lc minus arithmetic mean over all non-four vocabulary logits, and Lc-logsumexp(all logits). For every token store raw logit, centered logit, log probability, competition rank=1+count(strictly higher), tie count and model top1; group rank=best member. Edit and rotation relative to same clean state and edit minus rotation. Probability totals and all logsumexp in FP64.',
    primary='Directional hypothesis: in each target/wording the single 16269 large arm (U if blue, G if yellow), versus its own matched rotation, increases both raw blue-token logits by >=.25 and raises blue group more than it suppresses yellow. Competing yellow suppression/both/opposed changes admissible. Classify separately in three bases. b=delta blue group, y=-delta yellow, d=b+y. With matched control and d>=.5: blue if b>=2*d/3 and b>=.25; yellow analogously; both if each>=.25 and neither dominant; otherwise unresolved. Flag opposing term below -.25 separately. Negative/tiny/invalid contrasts retained. Never constrain percentages to [0,1].',
    gate='Within each of four cells need >=24/32 family cases and >=12/16 in both predetermined 3129 halves for a class. For blue/yellow also require mean b-y CI to exclude zero in matching direction. 40000 paired bootstrap draws over families per cell seed 313001; Bonferroni 12 across four cells and three bases. Both requires both contributions positive in each qualifying case. No across-basis universal classification unless same class in all required cells and bases. Raw and noncolor-centered agreement defines score-side classification only. Primary matched single arms must cover all 32 to compute confirmatory intervals; otherwise report missing.',
    secondary='Both blue aliases up >=.25 in raw/edit-minus-control; both yellow aliases down >=.25. For ranks predict neither blue alias worsens and at least one improves; predict neither yellow alias improves and at least one worsens. Score separately each with 24/32 and 12/half. No ranking/all-alias substitution for group effects. Report all nine arms including native paired GU and unedited-to-edited effects separately. Label strength and sign changes, individual aliases, canceled shifts, noncolor highest ID, conditional noncolor TV and KL(control||edit) and full TV/KL. Identify max disagreement between raw and logprob blue allocations and first counterexample to raw blue-dominance in each cell.',
    caveat='FP64 decomposition is an identity for each replayed logit vector; which side dominates is an empirical prediction. Softmax saturation and common shifts can change the attribution convention. Natural first-token flips and across-color specificity are separate.')


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def freeze():
    checked_dir(OUT,200*2**20,operation='颜色词末端读出')
    if (PARENT not in {r['id'] for r in read(OUT/'query-unit.json')['items']} or
            any(not (OUT/f'query-{k}.json').is_file() for k in ('lexical','partition','history','cross'))):
        raise ValueError('Dedup or source identity missing')
    old=read(SOURCE/'protocol.json')
    rules=RULES|dict(entry_sha=file_sha(ENTRY))
    plan=old|dict(title='B39 第16269单元干预后蓝词与黄词各自的词表读出',
        objective='在同一输出位，确定蓝黄相对优势中两个色词组如何分别移动，并检验与词表归一化和排名是否一致。',
        principle='从已归档的基线残差与实际编辑和对照位移复演原生末端词表，用逐词与分组的三种尺度分解同一分差。',
        hypothesis='单换时相对偏蓝主要由两个蓝词原始分数上升解释；黄色压低、两侧共同改变或归一化后归因变化作为竞争解释。',
        alternatives='反向抑制、共同变化、词形分歧、概率饱和、普通词表偏移或对照不合格。',criteria=rules['gate'],
        analysis=dict(method_version=METHOD,selection=rules,code_sha256=file_sha(ENTRY),scoring_sha256=digest(rules),
                      required_artifact_roles=['protocol','questions','case_results','results','native_field']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    path=OUT/'plan.json'
    if path.exists() and digest(read(path))!=digest(plan):
        raise ValueError('Plan already frozen')
    save(path,plan)


def terminal():
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    checked_model_snapshot()
    weights=read(MODEL/'model.safetensors.index.json')['weight_map']
    cfg=read(MODEL/'config.json')
    def load(name):
        with safe_open(MODEL/weights[name],framework='pt',device='cpu',backend='pread') as tensors:
            w=tensors.get_tensor(name)
            if w.dtype!=torch.bfloat16:
                raise ValueError('Wrong tensor precision')
            return w.cuda()
    norm=Qwen3RMSNorm(cfg['hidden_size'],eps=cfg['rms_norm_eps'])
    norm.load_state_dict({'weight':load('model.norm.weight')},assign=True)
    head=load('lm_head.weight')
    return lambda r:torch.nn.functional.linear(norm(r),head).float().cpu().numpy()


def logsum(x):
    peak=x.max()
    return float(peak+np.log(np.exp(x-peak).sum()))


def state(logits,choices):
    z=logits.astype('float64')
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite original vocabulary')
    ids=choices['蓝']+choices['黄']
    if len(ids)!=4 or len(set(ids))!=4 or not all(0<=i<len(z) for i in ids):
        raise ValueError('Color token identity differs')
    mask=np.ones(len(z),dtype=bool);mask[ids]=False
    other=z[mask]
    center=float(other.mean());total=logsum(z);other_total=logsum(other)
    raw=[logsum(z[choices[c]]) for c in '蓝黄']
    ranks=[int(1+(z>z[i]).sum()) for i in ids]
    token={str(i):dict(raw=float(z[i]),centered=float(z[i]-center),logp=float(z[i]-total),
                       rank=r,ties=int((z==z[i]).sum())) for i,r in zip(ids,ranks,strict=True)}
    report=dict(tokens=token,raw=raw,centered=[x-center for x in raw],logp=[x-total for x in raw],
        best_rank=[min(ranks[:2]),min(ranks[2:])],center=center,logZ=total,noncolor_logZ=other_total,
        top=int(z.argmax()),noncolor_top=int(np.flatnonzero(mask)[other.argmax()]))
    return report,(z-total,other-other_total)


def distribution(base,changed):
    out={}
    for k,p,q in zip(('full','noncolor'),base,changed,strict=True):
        pp,qq=np.exp(p),np.exp(q)
        out[k+'_tv']=float(.5*np.abs(pp-qq).sum())
        out[k+'_kl']=float(np.dot(pp,p-q))
    return out


def side(b,y,matched):
    d=b+y
    if not matched:return 'unmatched'
    if d<.5:return 'reverse' if d<=-.5 else 'small'
    if b>=2*d/3 and b>=.25:return 'blue'
    if y>=2*d/3 and y>=.25:return 'yellow'
    return 'both' if min(b,y)>=.25 else 'unresolved'


def contrast(start,end,ids,matched):
    out={}
    for k in BASES:
        b=end[k][0]-start[k][0];y=start[k][1]-end[k][1]
        out[k]=dict(blue=b,yellow_suppressed=y,margin=b+y,side=side(b,y,matched),opposed=min(b,y)<-.25)
    d=out['raw']['margin']
    if max(abs(out[k]['margin']-d) for k in BASES)>1e-9:
        raise ValueError('Margin decomposition inconsistent')
    raw=[end['tokens'][str(i)]['raw']-start['tokens'][str(i)]['raw'] for i in ids]
    ranks=[end['tokens'][str(i)]['rank']-start['tokens'][str(i)]['rank'] for i in ids]
    out.update(blue_alias_up=bool(min(raw[:2])>=.25),yellow_alias_down=bool(max(raw[2:])<=-.25),
               blue_rank_up=bool(max(ranks[:2])<=0 and min(ranks[:2])<0),yellow_rank_down=bool(min(ranks[2:])>=0 and max(ranks[2:])>0))
    return out


def panel(index,inputs,scored,checked,invoke):
    name=f'clean-{index:03d}.npz'
    with np.load(checked(name),allow_pickle=False) as f:
        ids=f['case_ids'].tolist()
        baseline=f['logits']
        residual=torch.from_numpy(f['r']).cuda().bfloat16()
    if len(set(ids))!=4 or not np.array_equal(invoke(residual),baseline):
        raise ValueError('Baseline vocabulary mismatch')
    questions=[inputs[k] for k in ids]
    rows=[scored[k] for k in ids]
    states=[];details=[];base_dist=[]
    for j,(q,r) in enumerate(zip(questions,rows,strict=True)):
        if (q['prompt']!=r['input'] or q['expected']!=r['target'] or r['native_file']!=name or r['native_row']!=j
                or r['token_id']!=q['token']['ids'][q['token']['read']] or q['token']['read']!=r['position']
                or r['run_id']!=PARENT or r['missing'] or r['donor']!=ids[j^1]):
            raise ValueError('Prompt, donor, token or parent differs')
        b,p=state(baseline[j],q['choices'])
        sign=1 if q['expected']=='蓝' else -1
        if b['top']!=r['actual_token_id'] or abs(sign*(b['raw'][0]-b['raw'][1])-r['clean'])>1e-5 or b['noncolor_top']!=r['base_noncolor']:
            raise ValueError('Baseline first token or margin differs')
        states.append(b);base_dist.append(p)
        details.append(dict(case_id=ids[j],source_row=j,baseline=b,arms={},choices=q['choices'],position=r['position'],token_id=r['token_id']))
    with np.load(checked(name.replace('clean','write')),allow_pickle=False) as data:
        if ids!=data['case_ids'].tolist():
            raise ValueError('Write shard or family differs')
        for group in ('single','rest','four'):
            for arm in ('G','U','GU'):
                key=group+'_'+arm
                measured={}
                for label,prefix in [('edit',''),('control','control_')]:
                    dv=torch.from_numpy(data[prefix+key]).cuda()
                    if dv.shape!=residual.shape or dv.dtype!=torch.float32:
                        raise ValueError('Raw write axes or precision differ')
                    x=(residual.float()+dv).bfloat16()
                    if not torch.equal(x.float()-residual.float(),dv):
                        raise ValueError('BF16 edit is not exactly attainable')
                    vocab=invoke(x)
                    batch=[]
                    for j,q in enumerate(questions):
                        b,p=state(vocab[j],q['choices'])
                        prev=rows[j]['effects'][key]
                        diff=b['raw'][0]-b['raw'][1]
                        if (b['top']!=prev[label+'_token'] or abs((diff if q['expected']=='蓝' else -diff)-prev[label])>1e-5
                                or not np.isclose(float(dv[j].norm()),prev['dose' if label=='edit' else 'control_dose'],rtol=1e-5)
                                or (label=='edit' and b['noncolor_top']!=prev['edit_noncolor'])
                                or states[j]['top']!=prev['restore_token'] or abs(rows[j]['clean']-prev['restore'])>1e-5):
                            raise ValueError('Original output, dose or restore identity differs')
                        batch.append((b,p))
                    measured[label]=batch
                for j,q in enumerate(questions):
                    e,ed=measured['edit'][j];c,cd=measured['control'][j]
                    tok=q['choices']['蓝']+q['choices']['黄']
                    prior=rows[j]['effects'][key]
                    valid=(prior['dose']>=.01 and .90*prior['dose']<=prior['control_dose']<=1.10*prior['dose'])
                    if valid!=prior['matched']:
                        raise ValueError('Control eligibility differs')
                    natural=contrast(states[j],e,tok,True)
                    rotation=contrast(states[j],c,tok,True)
                    net=contrast(c,e,tok,valid)
                    # Parent net uses correct minus rival, and control minus edited.
                    expected=-prior['net'] if q['expected']=='蓝' else prior['net']
                    if abs(net['raw']['margin']-expected)>1e-5:
                        raise ValueError('Parent color contrast differs')
                    details[j]['arms'][key]=dict(edit=e,control=c,natural=natural,rotation=rotation,net=net,matched=valid,
                        edit_distance=distribution(base_dist[j],ed),rotation_distance=distribution(base_dist[j],cd),
                        net_distance=distribution(cd,ed))
    return details


def coverage(group,eligible):
    halves=[sum(bool(eligible(r)) for r in group if r['fold']==h) for h in (0,1)]
    return dict(total=sum(halves),halves=halves,passed=min(halves)>=12 and sum(halves)>=24)


def summarize(records):
    result={}
    for frame in FRAMES:
        for color in '蓝黄':
            rs=[r for r in records if r['frame']==frame and r['target']==color]
            assert len({r['family_id'] for r in rs})==32 and all(sum(r['fold']==f for r in rs)==16 for f in (0,1))
            cells={}
            indices=np.random.default_rng(SEED).integers(32,size=(40000,32))
            for mode in BASES:
                effects=[r['net'][mode] for r in rs]
                b=np.array([v['blue'] for v in effects]);y=np.array([v['yellow_suppressed'] for v in effects])
                paired=(b-y)[indices].mean(1)
                ci=np.quantile(paired,[.025/12,1-.025/12]).tolist()
                covers={k:coverage(rs,lambda r:r['net'][mode]['side']==k) for k in ('blue','yellow','both')}
                labels=[k for k,v in covers.items() if v['passed'] and (k=='both' or (ci[0]>0 if k=='blue' else ci[1]<0))]
                cells[mode]=dict(median_blue=float(np.median(b)),median_yellow_suppressed=float(np.median(y)),
                    median_gap=float(np.median(b+y)),mean_blue=float(b.mean()),mean_yellow_suppressed=float(y.mean()),
                    counts=dict(Counter(v['side'] for v in effects)),opposed=sum(v['opposed'] for v in effects),cover=covers,
                    dominance=labels[0] if len(labels)==1 and all(r['matched'] for r in rs) else 'unresolved',difference_ci=ci)
            rank={k:coverage(rs,lambda r:r['matched'] and r['net'][k]) for k in ('blue_alias_up','yellow_alias_down','blue_rank_up','yellow_rank_down')}
            arms={}
            for key in rs[0]['other_arms']:
                entries=[r['other_arms'][key] for r in rs]
                valid=[e for e in entries if e['matched']]
                arms[key]=dict(matched=len(valid),median_net_gap=float(np.median([e['gap'] for e in valid])) if valid else None,
                    median_native_gap=float(np.median([e['native_gap'] for e in entries])),
                    median_control_gap=float(np.median([e['rotation_gap'] for e in entries])),
                    median_noncolor_tv=float(np.median([e['noncolor_tv'] for e in valid])) if valid else None,
                    noncolor_top_changed=sum(e['noncolor_top_changed'] for e in valid))
            worst=max(rs,key=lambda r:abs(r['net']['raw']['blue']-r['net']['logp']['blue']))
            result[frame+color]=dict(bases=cells,tokens=rank,arms=arms,worst=worst['case_id'],
                counter=next((r['case_id'] for r in rs if r['net']['raw']['side']!='blue' or not r['net']['blue_alias_up']),None))
    return result


def analyze(token_file):
    plan=read(OUT/'plan.json')
    if (plan['entrypoint_sha256']!=file_sha(ENTRY) or digest(plan['analysis']['selection'])!=digest(RULES|dict(entry_sha=file_sha(ENTRY)))
            or plan['acquisition']!=read(SOURCE/'protocol.json')['acquisition']):
        raise ValueError('Frozen analysis or original acquisition changed')
    cli=Client(token_file=token_file)
    proof=cli.request('/runs/'+PARENT+'/receipt?verify=true')
    if proof['receipt_sha256']!=RECEIPT or not proof['readback_verified'] or proof['plan_sha256']!=digest(read(SOURCE/'protocol.json')):
        raise ValueError('Parent not verified')
    pf=cli.preflight(plan)
    save(OUT/'preflight.json',pf)
    if (not any(m['run_id']==PARENT and m['suggestion']=='reuse_acquisition' for m in pf['matches'])
            or any(m['suggestion'] in ('reuse_results','already_running') for m in pf['matches'])):
        raise ValueError('Existing analysis or matching acquisition unavailable')
    rid='b39-vocab-side-'+digest(plan)[:22]
    dest=checked_dir(OUT/rid,180*2**20,operation='写入分词表读出')
    save(OUT/'registration.json',cli.start(pf,rid,'analysis_only','从同批原生残差和词表基线，首次以原始、去背景均值及全词表概率三种尺度区分是蓝词上移还是黄词下移。',PARENT))
    hashes={a['name']:a['sha256'] for a in proof['artifacts']}
    def checked(name):
        path=SOURCE/name
        if file_sha(path)!=hashes.get(name):
            raise ValueError('Source hash differs: '+name)
        return path
    save(dest/'protocol.json',plan);save(dest/'source-receipt.json',proof)
    shutil.copyfile(ENTRY,dest/'test.py')
    shutil.copyfile(checked('questions.jsonl'),dest/'questions.jsonl')
    roles={'protocol.json':'protocol','source-receipt.json':'reproducibility','test.py':'script',
           'questions.jsonl':'questions','output.log':'log','conclusion.json':'results'}
    records=[]
    report=dict(state='failed',run_id=rid,source_run=PARENT,source_receipt=RECEIPT,evidence='retrospective_unreviewed')
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        try:
            t0=time.monotonic()
            print('Validating archive, native precision and vocabulary',flush=True)
            inputs={r['case_id']:r for r in lines(checked('questions.jsonl'))}
            scored={r['case_id']:r for r in lines(checked('case_results.jsonl'))}
            original=read(checked('conclusion.json'))
            if len(inputs)!=128 or inputs.keys()!=scored.keys() or original['state']!='completed':
                raise ValueError('Parent cases incomplete')
            torch.set_num_threads(1)
            with GpuLease(),torch.no_grad(),(dest/'case_results.jsonl').open('w',encoding='utf8',buffering=1) as stream:
                roles['case_results.jsonl']='case_results'
                progress('词表重演',0,32,t0,SimpleNamespace(t=torch))
                invoke=terminal()
                for i in range(32):
                    full=panel(i,inputs,scored,checked,invoke)
                    name=f'readout-{i:03d}.json'
                    save(dest/name,dict(source=PARENT,run=rid,rows=full))
                    roles[name]='derived'
                    for detail in full:
                        case=detail['case_id'];s=scored[case]
                        arm='single_'+s['large_arm'];main=detail['arms'][arm]
                        arms={k:dict(matched=v['matched'],gap=v['net']['raw']['margin'],native_gap=v['natural']['raw']['margin'],
                            rotation_gap=v['rotation']['raw']['margin'],noncolor_tv=v['net_distance']['noncolor_tv'],
                            noncolor_top_changed=v['edit']['noncolor_top']!=v['control']['noncolor_top']) for k,v in detail['arms'].items()}
                        r=dict(case_id=case,family_id=s['family_id'],frame=s['frame'],target=s['target'],fold=s['fold'],position=s['position'],
                            token_id=s['token_id'],source_run=PARENT,run_id=rid,source_row=s['native_row'],file=name,large_arm=arm,
                            net=main['net'],matched=main['matched'],other_arms=arms)
                        stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');records.append(r)
                    if (i+1)%4==0:progress('词表重演',i+1,32,t0,SimpleNamespace(t=torch))
            if {r['case_id'] for r in records}!=inputs.keys() or len(records)!=128:
                raise ValueError('Derived cases incomplete')
            report.update(state='completed',cases=len(records),verified_logits_states=19*len(records),cells=summarize(records))
        except Exception as exc:
            report.update(state='failed',error=repr(exc),completed_cases=len(records))
            traceback.print_exc(file=log)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,
        retention='important' if v=='derived' else 'core') for k,v in roles.items()]))
    receipt=cli.submit(rid,dest/'archive-files.json',report['state'],
        json.dumps({k:v for k,v in report.items() if k!='cells'},ensure_ascii=False))
    if not receipt['readback_verified'] or receipt['plan_sha256']!=digest(plan):
        raise ValueError('Final receipt mismatch')
    save(OUT/'closeout.json',dict(run=rid,path=str(dest),source=PARENT,receipt=receipt['receipt_sha256'],
        state=report['state'],evidence=receipt['evidence_status'],artifacts=len(receipt['artifacts'])))
    print(report['state'],rid,flush=True)
    if report['state']=='failed':
        raise RuntimeError(report['error'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','analyze'])
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    freeze() if args.action=='freeze' else analyze(args.token_file)
