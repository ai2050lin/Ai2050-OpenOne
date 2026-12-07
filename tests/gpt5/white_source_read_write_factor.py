"""Decompose changes in fixed white-source groups on their archived open prompts."""
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np
import white_source_shape_community_discovery as source
from green_source_shape_technical import (CENTER, TOKEN_FILE, Center, Client, assert_closed,
    checked_dir, digest, file_sha, read, readback, save, validate_plan, parent_receipt)
from white_source_shape_field_preflight import lines


OUT = source.OUT.parent/'white_source_read_write_factor_v1'
SEARCH = OUT.parent/'colour_source_fallible_card_v1/initial-search.json'
SCRIPT = Path(__file__).resolve()
METHOD = 'qwen14-white-source-read-write-factor.v1'
RUN = 'qwen14-white-source-read-write-factor-v1'
PAIRS = [('recall','copy'), ('copy','foil'), ('copy','shape')]
RULE = ('For all nine frozen groups use the raw signed white-minus-gray A*dF/dA at original positions. '
        'For a pair with two nonzero A values infer both local slopes from the archived FP32 product. '
        'Attribute the product change symmetrically to delta A times mean slope and mean A times delta slope. '
        'Use absolute per-unit components to avoid signed cancellation when assessing component dominance. '
        'Report medians by original fit/evaluation families and frame, keep the two adverse families separately. '
        'Call a component descriptively dominant only if its median fraction is at least 2/3 in all four cells '
        'with full family counts and at least 99% identifiable coordinates per cell. Equal input prefixes at '
        'a selected site must have equal native A. Report zero-activation exclusions and reconstruction error. '
        'This identity concerns first-order attributed scores, not output changes or causal mediation.')


def log(msg):
    print(msg,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as f:
        print(msg,file=f)


def prepare(client):
    prior = read(source.OUT/'centre-search.json')['sources']
    group = parent_receipt(client,source.OUT,('protocol.json','questions.jsonl','frozen-communities.json','conclusion.json'))
    if group['status']!='current_center_verified' or client.request('/runs?method='+METHOD+'&limit=1')['total']:
        raise ValueError('Parent unavailable or analysis already registered')
    roots = {'full_fields':source.FIELD_OUT, 'reused_values':source.BASELINE,'reused_attribution':source.STABLE}
    for k,root in roots.items():
        p = prior[k]
        receipt = client.request('/runs/'+p['run_id']+'/receipt?verify=false')
        historical=read(root/'readback.json')
        if (receipt['receipt_sha256']!=p['current_receipt_sha256'] or receipt['archive_state']!='server_verified'
                or historical['receipt_sha256']!=receipt['receipt_sha256'] or not historical['all_objects_read_back']):
            raise ValueError('Source receipt changed: '+k)
        if any(file_sha(root/f)!=h for f,h in p['files'].items()):
            raise ValueError('Changed input file: '+k)
    plan = read(source.OUT/'protocol.json')
    selection = dict(rule=RULE,pairs=PAIRS,parent=group,fields={k:prior[k] for k in roots})
    plan.update(title='同词白色来源变化的原生激活与下游读出分解',objective='寻找由激活强度或下游敏感度主导的来源差异',
                principle=RULE,hypothesis='Some fixed groups have reproducible component dominance across four opened cells.',
                alternatives='Both components change, ties or changing activation sign, open selection bias.',
                criteria='Four per-cell descriptive medians, prefix identity and numerical closure as frozen.')
    plan['analysis']=dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(selection),
                          selection=selection,required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    check=client.preflight(plan)
    origin=prior['full_fields']['run_id']
    if not any(r['run_id']==origin and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing native parent')
    save(OUT/'preflight.json',check)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(SEARCH,OUT/'centre-search.json')
    shutil.copyfile(source.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    reg=client.start(check,RUN,'analysis_only','分解已归档的同词颜色局部归因，不重复推理。',origin)
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registration mismatch')
    save(OUT/'registration.json',reg)


def analyse():
    groups=read(source.OUT/'frozen-communities.json')['groups']
    split=read(source.RULES_OUT/'frozen-graph-rules.json')['split']
    nodes=np.array(sorted({i for g in groups for i in g['members']}))
    indices={g['id']:np.searchsorted(nodes,g['members']) for g in groups}
    panel=lines(OUT/'questions.jsonl')
    source.progress=log
    data=defaultdict(dict)
    for q,s,a in source.case_fields(panel,want_a=True):
        data[q['family_id'],q['frame']][q['arm']]=(q,a.reshape(-1)[nodes].astype('d'),s[1,nodes].astype('d'))
    if len(panel)!=384 or len(data)!=96 or len(groups)!=9:
        raise ValueError('Wrong frozen panel')
    rows=[]
    prefix_counts=[0,0]
    for (family,frame),parts in data.items():
        split_name='fit' if family in split['fit_families'] else ('eval' if family in split['eval_families'] else 'adverse')
        for left,right in PAIRS:
            (l,a,s),(r,b,t)=parts[left],parts[right]
            visible=np.array([l['input_ids'][:i+1]==r['input_ids'][:j+1] for i,j in zip(l['token_sites'],r['token_sites'])])
            eq=visible[(nodes//source.UNITS)%3]
            prefix_counts[0]+=int(eq.sum())
            prefix_counts[1]+=int(np.sum(eq & (a!=b)))
            valid=(a!=0)&(b!=0)
            if np.any((a==0)&(s!=0)) or np.any((b==0)&(t!=0)):
                raise ValueError('Zero activation with nonzero attribution')
            da=np.divide(s,a,out=np.zeros_like(a),where=valid)
            db=np.divide(t,b,out=np.zeros_like(b),where=valid)
            change_a=(a-b)*(da+db)/2
            change_read=(a+b)*(da-db)/2
            for name,idx in indices.items():
                j=idx[valid[idx]]
                x,y=change_a[j],change_read[j]
                delta=(s-t)[j]
                denom=float(np.abs(x).sum()+np.abs(y).sum())
                error=float(np.max(np.abs(x+y-delta),initial=0))
                if not np.all(np.abs(x+y-delta)<=1e-10*(1+np.abs(x)+np.abs(y))):
                    raise ValueError('Product decomposition does not close')
                rows.append(dict(family=family,noun=l['noun'],frame=frame,cohort=split_name,left=left,right=right,
                    group=name,nodes=len(idx),identified=len(j),missing_delta=float((s-t)[idx[~valid[idx]]].sum()),
                    signed_activation=float(x.sum()),signed_sensitivity=float(y.sum()),identified_score_change=float(delta.sum()),
                    sensitivity_fraction=float(np.abs(y).sum()/denom) if denom else None,closure_error=error))
    if prefix_counts[1] or not prefix_counts[0]:
        raise ValueError('Equal prefix native A control failed: '+str(prefix_counts))
    report={}
    for left,right in PAIRS:
        item={}
        for name in indices:
            cells={}
            fractions=[]
            for cohort,n in [('fit',30),('eval',16),('adverse',2)]:
                for frame in (0,1):
                    cell=[x for x in rows if (x['group'],x['left'],x['right'],x['cohort'],x['frame'])==(name,left,right,cohort,frame)]
                    f=[x['sensitivity_fraction'] for x in cell if x['sensitivity_fraction'] is not None]
                    med=float(np.median(f)) if f else None
                    coverage=sum(x['identified'] for x in cell)/sum(x['nodes'] for x in cell)
                    cells[cohort+str(frame)]=dict(n=len(cell),defined=len(f),coverage=coverage,median_sensitivity_fraction=med)
                    if len(cell)!=n:
                        raise ValueError('Missing family')
                    if cohort!='adverse':
                        fractions.append(med if len(f)==n and coverage>=.99 else None)
            category='mixed_or_incomplete'
            if None not in fractions:
                if min(fractions)>=2/3:
                    category='sensitivity'
                elif max(fractions)<=1/3:
                    category='activation'
            item[name]=dict(cells=cells,dominant=category)
        report[left+'-'+right]=item
    save(OUT/'case_results.json',rows)
    save(OUT/'conclusion.json',dict(groups=report,rows=len(rows),n_unique_nodes=len(nodes),prefix_tests=prefix_counts,
          unidentifiable=sum(x['nodes']-x['identified'] for x in rows),max_closure_error=max(x['closure_error'] for x in rows),
          open_only=True,gpu_seconds=0))


def main():
    checked_dir(OUT,300*2**20,operation='开放白色单元读写分解')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client)
    if not (OUT/'conclusion.json').exists():
        analyse()
    roles={'case_results.json':'case_results','conclusion.json':'results','runtime.log':'log','questions.jsonl':'questions',
           'protocol.json':'protocol',SCRIPT.name:'script','registration.json':'reproducibility','preflight.json':'reproducibility',
           'centre-search.json':'reproducibility'}
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','开放白色九组的激活与下游敏感度分解。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
