"""Test a newly held-out basic color pair without refitting the red/blue source path."""

from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
SCRIPT = ROOT/'tests/glm5/color_palette_transfer.py'
sys.path[:0] = [str(ROOT),str(SCRIPT.parent)]

import color_source_receiver as base
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ORDER = {'yellow_green':('黄','绿'),'violet_orange':('紫','橙'),'pink_brown':('粉','棕'),
         'black_white':('黑','白'),'gray_blue':('灰','蓝')}
SEED = 31121001
SPLITS = ('confirm','heldout_frame')
FAMILIES = 32


def sources():
    return base.sources() | {SCRIPT.relative_to(ROOT).as_posix():file_sha(SCRIPT)}


def parent_report(work):
    report = base.read(work/'conclusion.json')
    receipt = base.read(work/'server-receipt.json')
    if (report.get('state')!='source_receiver_supported' or receipt.get('archive_state')!='server_verified'
            or not receipt.get('readback_verified') or report['run_id']!=receipt.get('run_id')):
        raise ValueError('Source-to-B36 rescue and verified red/blue receipt are required')
    return report,receipt


def material(tokenizer, pair_name):
    pair = ORDER[pair_name]
    index = tuple(ORDER).index(pair_name)
    choices = {color:sorted({tokenizer.encode(form,add_special_tokens=False)[0] for form in (color,color+'色')}) for color in pair}
    if set(choices[pair[0]]) & set(choices[pair[1]]):
        raise ValueError('Disjoint answer-prefix sets are required')
    rows = []
    for s,split in enumerate(SPLITS):
        for c,contrast in enumerate(base.CONTRASTS):
            for i in range(FAMILIES):
                code = 953000+2000*index+500*s+100*c+i
                name=f'palette-{pair_name}-{split}-{contrast}-{i:03d}'
                notes=random.Random(SEED+code).sample(base.prior.NOTES,len(base.prior.NOTES))
                length,early=('standard','extended')[i//4%2],bool(i//2%2)
                assigned=pair[::(-1 if i//8%2 else 1)]
                cases=[]
                for arm in range(2):
                    target=(i%2)^arm if c else i%2
                    values=assigned[::-1] if not c and arm else assigned
                    row=base.prior.prompt_for(tokenizer,code,target,values,notes,length,'register' if s==0 else 'dispatch',early)
                    lines=row['input'].splitlines()
                    for j,line in enumerate(lines):
                        for label,old,new in zip(row['labels'][2:],('白','黑'),('金','银'),strict=True):
                            if label in line:
                                lines[j]=line.replace(old,new)
                    if s:
                        lines[-1]=f"请核对编号 {row['labels'][target]} 的外壳颜色。只写颜色，不写说明。"
                    full=tokenizer.apply_chat_template([{'role':'user','content':'\n'.join(lines)}],tokenize=False,
                                                       add_generation_prompt=True,enable_thinking=False)
                    encoded=tokenizer(full,add_special_tokens=False,return_offsets_mapping=True)
                    original=[next(line for line in lines if row['labels'][j] in line) for j in (0,1)]
                    regions=base.prior.spans(encoded['offset_mapping'],full,{f'record{j}':line for j,line in enumerate(original)})
                    color_positions=[full.index(line)+line.index(values[j]) for j,line in enumerate(original)]
                    slots=[next(i for i,(a,b) in enumerate(encoded['offset_mapping']) if a<=position<b) for position in color_positions]
                    ids=encoded['input_ids']
                    assert 480<=len(ids)<=base.PAD-6
                    row.update(input='\n'.join(lines),prompt=full,token={'ids':ids,'slots':slots,'regions':regions,'read':len(ids)-1},
                               case_id=f'{name}-{arm}',family_id=name,expected=values[target],assigned=list(values),
                               split=split,contrast=contrast,target=target,early=early,length=length,choices=choices)
                    cases.append(row)
                if not c:
                    base.prior.validate_pair(cases)
                else:
                    a,b=(r['token'] for r in cases)
                    changes=[j for j,(x,y) in enumerate(zip(a['ids'],b['ids'],strict=True)) if x!=y]
                    assert a['slots']==b['slots'] and a['regions']==b['regions'] and changes and min(changes)>max(a['regions']['record1'])
                    assert cases[0]['expected']!=cases[1]['expected']
                rows.extend(cases)
    return rows


def prepare(previous, pair_name):
    from transformers import AutoTokenizer

    report,receipt = parent_report(previous)
    frozen = {contrast:base.read(previous/f'frozen-{contrast}.json') for contrast in base.CONTRASTS}
    out=checked_dir(base.OUT/'palette'/pair_name,4*2**30,operation='冻结颜色迁移试验')
    rows = material(AutoTokenizer.from_pretrained(base.prior.MODEL,local_files_only=True),pair_name)
    qpath=out/'questions.jsonl'
    base.prior.jsonl(qpath,rows)
    qsha,code=file_sha(qpath),sources()
    original=base.read(base.OUT/'plan.json')
    rules={'parent_run':report['run_id'],'parent_receipt':receipt['receipt_sha256'],'source':original['analysis']['selection']['source'],
           'receiver':report['candidate'],'frozen_predictors':frozen,'pair':ORDER[pair_name],'source_files':code,
           'min_gain':.02,'dose_range':[.90,1.10],'max_generated_tokens':6,'scoring':'frozen disjoint first-token sets plus exact full reply'}
    plan={**original,'title':'长档案颜色迁移：'+''.join(ORDER[pair_name])+'，不重选红蓝路径',
          'objective':'检验在红蓝已过门的来源写入与 B36 恢复能否迁移到未见颜色组合。',
          'criteria':'每种配对与留出分别过原三项75%行为门及75%完整贪心输出门。冻结预测须超过冻结的两种基线2%且家族差值区间下界大于零。通过后同位匹配、原生救援继续使用红蓝效应门。完整答案与首token分开。',
          'dataset':{'id':'long-color-transfer-'+pair_name,'revision':'1','case_count':len(rows),'content_sha256':qsha,
                     'questions_file_sha256':qsha,'split_manifest_sha256':digest([(r['family_id'],r['split']) for r in rows]),
                     'exposure':'Disjoint numbered families and unseen color pair; no fitting on this panel.'},
          'acquisition':{**original['acquisition'],'inputs_sha256':digest([r['token']['ids'] for r in rows]),
                         'entrypoint_sha256':file_sha(SCRIPT),'questions_file_sha256':qsha,'code_sha256':digest(code),
                         'seed':SEED,'environment_sha256':digest(runtime_identity())},
          'analysis':{**original['analysis'],'method_version':'color-source-palette-transfer.v1','selection':rules,
                      'code_sha256':digest(code),'scoring_sha256':digest(rules)}, 'entrypoint_sha256':file_sha(SCRIPT)}
    validate_plan(plan)
    save(out/'plan.json',plan)
    print(json.dumps({'pair':pair_name,'views':len(rows),'plan_sha256':digest(plan)},ensure_ascii=False),flush=True)


def score(model, panels, run):
    for panel in panels:
        logits=panel['logits']
        for row,token,margin in zip(panel['rows'],logits.argmax(1),base.get_margins(logits,panel['rows']),strict=True):
            yield {'case_id':row['case_id'],'family_id':row['family_id'],'run_id':run,'input':row['prompt'],
                   'expected':[row['expected'],row['expected']+'色'],'actual':model.tok.decode([int(token)]),
                   'actual_token_id':int(token),'signed_margin':float(margin),'split':row['split'],
                   'length':row['length'],'early':row['early'],'correct_first_token':int(token) in row['choices'][row['expected']]}


def transfer_predictions(panel,pair,frozen):
    sign=dict(zip(pair,base.prior.COLORS,strict=True))
    rows=[{**r,'assigned':[sign[x] for x in r['assigned']],'expected':sign[r['expected']]} for r in panel['rows']]
    ridge=[[[np.asarray(a) for a in m] for m in models] for models in frozen['ridge']]
    return base.predict_results({**panel,'rows':rows},(frozen['coordinates'],frozen['random'],ridge))


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    p,work=Path(os.environ['AI2050_TEST_QUESTIONS']),Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,preflight,review=[base.read(p.parent/name) for name in ('protocol.json','preflight.json','review.json')]
    rules=plan['analysis']['selection']
    if (not review.get('server_run_id') or not preflight.get('preflight_id') or preflight.get('plan_sha256')!=digest(plan)
            or file_sha(p)!=plan['dataset']['questions_file_sha256'] or rules['source_files']!=sources()):
        raise ValueError('invalid frozen archive identity')
    rows=[json.loads(line) for line in p.read_bytes().splitlines()]
    run=review['server_run_id']
    records,artifacts,qualified,subsets={},[],[],{}
    report={'run_id':run,'pair':rules['pair'],'behavior':{},'prediction':{},'effects':{},'rescue':{}}
    base.prior.checked_model_snapshot()
    print(json.dumps({'stage':'prepared_for_cuda','run':run},ensure_ascii=False),flush=True)
    with GpuLease():
        model=Engine()
        try:
            with model.t.no_grad():
                for split in SPLITS:
                    for contrast in base.CONTRASTS:
                        key=f'{split}-{contrast}'
                        started=time.monotonic()
                        subset=[r for r in rows if r['split']==split and r['contrast']==contrast]
                        subsets[key]=subset
                        scored=list(score(model,base.panels_for(model,subset,started,False),run))
                        base.generation(model,subset,scored,started)
                        records.update((x['case_id'],x) for x in scored)
                        behavior=base.prior.gate(scored) | {'free_correct':sum(x['free_correct'] for x in scored),'n':len(scored)}
                        report['behavior'][key]=behavior
                        print(json.dumps({'panel':key,'behavior':behavior},ensure_ascii=False),flush=True)
                        if not behavior['passed'] or behavior['free_correct']<.75*behavior['n']:
                            continue
                        panel=base.measure(model,subset,rules['receiver'],started)
                        pred,values=transfer_predictions(panel,rules['pair'],rules['frozen_predictors'][contrast])
                        effect=base.effects(panel,False) | {'numeric':base.numeric(panel)}
                        report['prediction'][key],report['effects'][key]=pred,effect
                        base.record_panel(panel,work,key,records,artifacts,values)
                        if effect['passed'] and effect['numeric']['passed'] and all(r['passed'] for r in pred.values()):
                            qualified.append(key)
                        print(json.dumps({'panel':key,'prediction':pred,'effect':effect},ensure_ascii=False),flush=True)
                if len(qualified)==4:
                    for key in qualified:
                        panel=base.measure(model,subsets[key],rules['receiver'],time.monotonic(),True)
                        report['rescue'][key]=base.effects(panel,True)|{'numeric':base.numeric(panel)}
                        base.record_panel(panel,work,'rescue-'+key,records,artifacts)
        finally:
            model.close()
    report['state']='palette_transfer_supported' if len(report['rescue'])==4 and all(r['passed'] and r['numeric']['passed']
                    for r in report['rescue'].values()) else 'palette_transfer_gate_not_passed'
    base.prior.jsonl(work/'case_results.jsonl',records.values())
    save(work/'conclusion.json',report)
    save(work/'artifacts.json',{'schema':'research_test_files.v1','files':artifacts})
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(Path(sys.argv[2]).resolve(),sys.argv[3])
    else:
        collect()
