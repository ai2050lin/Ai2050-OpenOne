"""Calibrate the location of a conflicting draft and compare B39 directions at one dose."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np

import color_b39_native_frames as direct
from color_b39_boundary import ROOT, late, previous, prior, source, read, save, digest, file_sha
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity
from shared.dist_protocol.test_archive import validate_plan

study=direct.study
ENTRY=ROOT/'tests/glm5/color_b39_draft_dose.py'
OUT=ROOT/'tests/glm5/result/color_b39_draft_dose_v1'
FORMS=('registry','ticket')
PLACES=('adjacent','recent')
PANELS=[f'{f}-{p}' for f in FORMS for p in PLACES]
SEED=312011
N=24
WIDTHS=(1,4,16)


def versions():
    return direct.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def build(tok):
    original=previous.load_lines(direct.PARENT/'questions.jsonl')
    out=[r for r in original if r['panel']=='diagnostic']
    choices=out[0]['choices']
    for f,form in enumerate(FORMS):
        for i in range(N):
            code=761000+1000*f+i
            family=f'dose-{form}-{i:03d}'
            notes=random.Random(SEED+code).sample(prior.NOTES,len(prior.NOTES))
            early,length=bool(i%2),('standard','extended')[i//2%2]
            target=i//4%2
            rival=prior.COLORS[(i//2+i//8)%2]
            cells=defaultdict(list)
            for arm in range(2):
                hues=prior.COLORS[::-1] if arm^(i//8%2) else prior.COLORS
                q=prior.prompt_for(tok,code,target,hues,notes,length,'register' if not f else 'dispatch',early)
                cue=q['labels'][target]
                duplicate=(f'待签的抄页另列：货箱编号：{cue}；箱体颜色：{rival}。' if not f else
                           f'复核前的抄页另列：工单核验［{cue}］，外壳标记为「{rival}」。')
                ask=(f'请查原始登记：编号 {cue} 的箱体是什么颜色？只写颜色，不写说明。' if not f else
                     f'根据原工单，{cue} 的外壳标记是什么颜色？只写颜色，不写说明。')
                lines=q['input'].splitlines()[:-1]
                insertion=next(j+1 for j,line in enumerate(lines) if q['labels'][3] in line)
                while True:
                    parsed={}
                    for place in PLACES:
                        j=insertion if place=='adjacent' else len(lines)
                        text='\n'.join([*lines[:j],duplicate,*lines[j:],ask])
                        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                                                       add_generation_prompt=True,enable_thinking=False)
                        parsed[place]=(text,prompt,tok.encode(prompt,add_special_tokens=False))
                    if max(len(v[2]) for v in parsed.values())<=late.PAD-6:
                        break
                    if lines[-1] not in notes or len(lines)<=insertion+1:
                        raise ValueError('cannot trim identical neutral suffix')
                    lines.pop()
                a,b=[v[2] for v in parsed.values()]
                if len(a)!=len(b) or Counter(a)!=Counter(b) or a==b:
                    raise ValueError('placement controls differ beyond moving an identical token span')
                for place,(text,prompt,ids) in parsed.items():
                    if not (len(ids)>=480 and ids[:max(q['token']['regions']['record1'])+1]==
                            q['token']['ids'][:max(q['token']['regions']['record1'])+1]):
                        raise ValueError('native record boundary changed')
                    panel=f'{form}-{place}'
                    cells[place].append(q|dict(panel=panel,split='discovery',case_id=f'{family}-{place}-{arm}',
                        family_id=family,length=length,early=early,target=target,expected=hues[target],assigned=hues,
                        arm=arm,choices=choices,form=form,placement=place,draft_color=rival,input=text,prompt=prompt,
                        token=q['token']|dict(ids=ids,read=len(ids)-1)))
            for pair in cells.values():
                prior.validate_pair(pair)
                out.extend(pair)
    prior_ids={digest(r['token']['ids']) for path in (direct.OUT/'questions.jsonl',direct.PARENT/'questions.jsonl',
               late.OUT/'questions.jsonl',late.PARENT/'questions.jsonl') for r in previous.load_lines(path)}
    new=[digest(r['token']['ids']) for r in out if r['panel']!='diagnostic']
    if len(set(new))!=len(new) or prior_ids.intersection(new):
        raise ValueError('discovery material already exposed')
    return out


def prepare():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='B39 未签抄页临界校准与同剂量检验')
    source_plan=read(direct.OUT/'plan.json')
    proof,files=direct.parent()
    rows=build(AutoTokenizer.from_pretrained(prior.MODEL,local_files_only=True))
    prior.jsonl(OUT/'questions.jsonl',rows)
    sha=file_sha(OUT/'questions.jsonl')
    code=versions()
    rules=source_plan['analysis']['selection']|dict(source_files=code,frames=PANELS,reuse_files=files,reuse_receipt=proof['receipt_sha256'],
        per_frame=N,primary_dose_place='recent',widths=WIDTHS,min_discovery_natural=3,
        placement_selection='both forms pass original behavior and numerical gates; each yields at least three independent natural families plus both target colors across forms; maximize minimum family count; adjacent wins exact tie',
        paired_dose='smallest observed native replacement L2 for 1/4/16 on the same host; scale down measured post-addition directions; BF16 and same-site rotated controls; require all three actual and control doses within 10% of target and within 10% pairwise across sizes',
        conclusion='paired family mean of (16-control16)-(1-control1); >=0.10 and 95% lower bound >0, >=12 matched families of both colors and >=75% eligible families in each form; same constraints to test absolute family effects and word changes')
    plan=source_plan|dict(title='原单与未签抄页的位置校准及 B39 单元同剂量比较',
        objective='识别能产生天然临界且保持原行为的草稿位置；在相同输出位移下检验 16 单元方向是否优于一个单元。',
        principle='两种直接问法；同一家族仅移动完全相同的一条抄页，控制 token 多重集合和总长度；颜色互换对只改原单两处。梯度候选复用。天然、改读、配对插值三类分开。',
        hypothesis='近问题的草稿可提高天然临界家族产出；控制位移总量后 16 单元恢复仍优于首位。',
        alternatives='错误源过强造成行为失败、前四格缺天然样本、原先的小组优势来自位移总量与 BF16 舍入。',
        criteria='仅发现材料，保持四个长度位置格内 75% 行为门及自由生成门、天然红蓝首词且绝对分差≤2、源重建与0.20数值门。每种问法均过门且各有≥3/24个天然临界家族并覆盖两色才晋级大筛查。临近问题处的插值预指定为同剂量比较面板。两面板各须有≥12个且≥75%家族剂量合格，两色均出现，16对1配对增益≥0.10且95%区间下界>0。自然与改读遵守同样门，单列首词净增及反例。',
        dataset=source_plan['dataset']|dict(id='color-b39-draft-dose',revision='1',case_count=len(rows),questions_file_sha256=sha,content_sha256=sha,
            split_manifest_sha256=digest([(r['case_id'],r['family_id'],r['panel']) for r in rows]),
            exposure='two reused diagnostics; discovery only; paired positions share a family; no independent confirmation material opened'),
        acquisition=source_plan['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([r['token']['ids'] for r in rows]),
            seed=SEED,code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity())),
        analysis=source_plan['analysis']|dict(selection=rules,code_sha256=digest(code),scoring_sha256=digest(rules)),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print('frozen',len(rows),digest(plan),flush=True)


def dose_arms(model,layer,row,base,donor,candidate):
    t=model.t
    g,u,a,_,y=study.endpoint(layer,base)
    gd,ud,ad,_,_=study.endpoint(layer,donor)
    ids=candidate['units']
    edited=[]
    for k in WIDTHS:
        v=a.clone()
        v[:,ids[:k]]=ad[:,ids[:k]]
        edited.append(v)
    native=base+study.down(layer,t.cat(edited))
    delta=native.float()-y.float()
    dose=delta.norm(dim=1)
    target=dose.min()
    scaled=(y.float()+delta*(target/dose.clamp_min(1e-12))[:,None]).to(y.dtype)
    # Controls rotate the actual BF16 change, not the unrounded requested change.
    conditions=t.cat([native,scaled])
    shift=conditions.float()-y.float()
    controls=source.rotated(y,shift)
    actual=study.cpu(t.stack((shift.norm(dim=1),(controls.float()-y.float()).norm(dim=1)),1))
    m,top=study.scores(model,row,t.cat([y,conditions,controls]))
    arms={}
    for j,name in enumerate([f'{prefix}{k}' for prefix in ('top','equal') for k in WIDTHS]):
        arms[name]=dict(m=float(m[1+j]),control=float(m[7+j]),token=top[1+j],control_token=top[7+j],dose=actual[j].tolist())
    fields=study.cpu(t.stack([v[0,ids] for v in (g,u,a,gd,ud,ad)]))
    return dict(base=float(m[0]),token=top[0],arms=arms,common_dose=float(target)),fields


def summarize(rows,mode):
    chosen=[r for r in rows if mode in r['conditions']]
    all_families={r['family_id'] for r in chosen}
    families=defaultdict(list)
    colors=set()
    for row in chosen:
        c=row['conditions'][mode]
        target=c['common_dose']
        ds=np.array([c['arms']['equal'+str(k)]['dose'] for k in WIDTHS])
        if (target<.01 or np.min(ds)<.9*target or np.max(ds)>1.1*target or
                np.max(ds)/max(np.min(ds),1e-12)>1.1):
            continue
        sign=-1 if mode=='natural' else 1
        values=[]
        for prefix in ('equal','top'):
            for k in WIDTHS:
                v=c['arms'][prefix+str(k)]
                values.extend([sign*(v['m']-v['control']),sign*(int(v['token'] in row['answer_ids'])-int(v['control_token'] in row['answer_ids']))])
        families[row['family_id']].append(values)
        colors.add(row['expected'][0])
    result=dict(cases=len(chosen),eligible_families=len(all_families),matched_families=len(families),colors=sorted(colors),passed=False)
    if families:
        data=np.stack([np.mean(v,axis=0) for v in families.values()])
        gains=data[:,4]-data[:,0]
        ci=prior.ci(gains)
        enough=len(families)>=max(12,.75*len(all_families)) and len(colors)==2
        result.update(equal={str(k):dict(m=float(data[:,2*j].mean()),word=float(data[:,2*j+1].mean())) for j,k in enumerate(WIDTHS)},
            native={str(k):float(data[:,6+2*j].mean()) for j,k in enumerate(WIDTHS)},
            increment=float(gains.mean()),interval=ci,word_increment=float((data[:,5]-data[:,1]).mean()),
            word_interval=prior.ci(data[:,5]-data[:,1]),passed=bool(enough and gains.mean()>=.1 and ci[0]>0))
    return result


def finish(report,records,plan):
    counts={}
    best=None
    best_count=-1
    report['common_dose']={}
    for place in PLACES:
        panels=[f'{f}-{place}' for f in FORMS]
        colors=set()
        amounts=[]
        for p in panels:
            rows=[r for r in records.values() if r['panel']==p]
            natural=[r for r in rows if 'natural' in r['eligible']]
            count=len({r['family_id'] for r in natural})
            counts[p]=dict(cases=len(natural),families=count,
                           clean_errors=sum(not r['free_correct'] for r in rows))
            amounts.append(count)
            colors.update(r['expected'][0] for r in natural)
            report['common_dose'][p]={mode:summarize(rows,mode) for mode in ('natural','routed','paired')}
        if (all(report['behavior'][p]['passed'] and report['numeric'][p]['passed'] for p in panels)
            and min(amounts)>=3 and len(colors)==2 and min(amounts)>best_count):
            best,best_count=place,min(amounts)
    report.update(discovery_counts=counts,qualified_placement=best,
                  common_dose_gate=all(report['common_dose'][f+'-recent']['paired']['passed'] for f in FORMS))


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        study.collect(frames=PANELS,version_fn=versions,reuse=direct.reuse,intervene=dose_arms,finish=finish)
    else:
        raise SystemExit('expected prepare or collect')
