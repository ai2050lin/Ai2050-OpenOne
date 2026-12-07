"""How many independent matched red right/wrong pairs can the actual materials ever supply?"""
from collections import Counter,defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode
import plant_fruit_name_signal as experiment
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions
from white_source_shape_field_preflight import lines

OUT=experiment.OUT.parent/'plant_fruit_red_pair_capacity_v1'
SCRIPT=Path(__file__)
METHOD='fruit-red-pair-material-capacity.v1'
RUN='fruit-red-pair-material-capacity-v1'
RULE='Using only original prompts and their independent fruit reference sets, before considering any generated answers: split each stratum by red listed vs absent. Sum min(n_listed,n_absent) across strata. Nested strata: all, same botanical family, additionally equal reference-set size, additionally equal name-token length, additionally equal name word count. No model predictions in capacity. Also compute maximum pairs of the SAME two genera compatible across all four expressions and save exact missing-side counts. This is a deterministic upper bound on red matched-output pairs, never evidence concerning model behavior.'


def capacity(items,keys):
    groups=defaultdict(lambda:[[],[]])
    for q in items:
        signature=tuple(q[k] for k in keys)
        groups[signature][int(q['listed'])].append(q['genus'])
    out=[]
    for key,(negative,positive) in sorted(groups.items()):
        out.append(dict(features=dict(zip(keys,key)),absent=sorted(negative),listed=sorted(positive),capacity=min(len(negative),len(positive)),
            add_listed_to_balance=max(0,len(negative)-len(positive)),add_absent_to_balance=max(0,len(positive)-len(negative))))
    return dict(upper=sum(r['capacity'] for r in out),strata=out)


def compute(qs):
    rows=[]
    for q in qs:
        rows.append(dict(case_id=q['case_id'],genus=q['family_id'],cohort=q['cohort'],family=q['botanical_family'],size=len(q['answers']),
            listed='red' in q['answers'],refs=q['answers'],ntok=len(q['span']),words=len(q['display'].split()),mode=q['mode'],frame=q['frame']))
    write_questions(OUT/'case_results.jsonl',rows)
    report={}
    for cohort in ('fit','held'):
        panels={}
        union=defaultdict(dict)
        for mode in ('common','latin'):
            for frame in (0,1):
                group=[r for r in rows if (r['cohort'],r['mode'],r['frame'])==(cohort,mode,frame)]
                assert len(group)==48 and len({q['genus'] for q in group})==48
                keys=['family','size','ntok','words']
                tiers=[capacity(group,keys[:i]) for i in range(5)]
                upper=[t['upper'] for t in tiers]
                assert upper==sorted(upper,reverse=True)
                panels[f'{mode}-{frame}']=dict(listed=sum(r['listed'] for r in group),bounds=upper,strict_strata=tiers[-1]['strata'])
                for r in group:
                    dest=union[r['genus']]
                    dest.update(genus=r['genus'],listed=r['listed'],size=r['size'],family=r['family'])
                    dest[f'{mode}{frame}']=(r['ntok'],r['words'])
        same=capacity(list(union.values()),['family','size','common0','common1','latin0','latin1'])
        assert same['upper']<=min(r['bounds'][-1] for r in panels.values())
        report[cohort]=dict(panels=panels,same_pairs_all_four=same,required=12)
    save(OUT/'conclusion.json',dict(cohorts=report,tiers=['all','family','family+palette size','+name token length','+name word count'],new_gpu_seconds=0))


def main():
    checked_dir(OUT,8*2**20,operation='果色严格配对材料容量')
    cli=Client(CENTER,token_file=TOKEN_FILE)
    center=Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    loc=read(experiment.OUT/'run-location.json')
    origin=loc['run_id']
    record=Path(loc['record'])
    if not (OUT/'registration.json').exists():
        queries={}
        for k,v in [('method',METHOD),('q','果色'),('q','同答红色')]:
            r=cli.request('/runs?'+urlencode({k:v,'limit':100}))
            queries[v]=dict(total=r['total'],ids=[i['id'] for i in r['items']])
        if queries[METHOD]['total']:
            raise ValueError('Already registered')
        live=cli.request('/runs/'+origin+'/receipt?verify=true')
        files={a['name']:a['sha256'] for a in live['artifacts']}
        if not live['readback_verified'] or any(file_sha(record/k)!=files[k] for k in ('protocol.json','questions.jsonl')):
            raise ValueError('Archive mismatch')
        plan=read(record/'protocol.json')
        settings=dict(rule=RULE,parent=live['receipt_sha256'],questions=files['questions.jsonl'])
        plan.update(title='果色同答红色的严格材料配对容量与缺口',objective='现有材料在看到模型回答前，最多能构成多少对同科、同参照数、等词元与等词数的红色正反例？',
            criteria='Capacity below 12 in any panel rules out the prespecified matched test on this set even if every answer were red.',principle=RULE,
            hypothesis='The material alone can rule out sufficient strict matched pairs.',alternatives='Even feasible pairs may fail to produce the same actual answer.',
            analysis=dict(method_version=METHOD,selection=settings,scoring_sha256=digest(settings),code_sha256=file_sha(SCRIPT),required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility']))
        validate_plan(plan)
        check=cli.preflight(plan)
        if not any(m['run_id']==origin and 'same_acquisition_key' in m['reasons'] for m in check['matches']):
            raise ValueError('Source missing from preflight')
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',check)
        save(OUT/'centre-search.json',queries)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','沿用原材料与严格配对规则，量化无需观察模型答案即可判断的容量与缺口。',origin))
        shutil.copyfile(record/'questions.jsonl',OUT/'questions.jsonl')
    plan=read(OUT/'protocol.json')['analysis']
    if plan['code_sha256']!=file_sha(SCRIPT) or plan['selection']['questions']!=file_sha(OUT/'questions.jsonl'):
        raise ValueError('Frozen material or method differs')
    try:
        compute(lines(OUT/'questions.jsonl'))
        status='completed'
        msg='All eight panels and two across-expression capacities recorded.'
    except Exception as exc:
        status='failed'
        msg=repr(exc)
        save(OUT/'conclusion.json',dict(status=status,reason=msg))
    (OUT/'runtime.log').write_text(msg+'\n',encoding='utf8')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    roles={'protocol.json':'protocol','preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility',
        'case_results.jsonl':'case_results','conclusion.json':'results','questions.jsonl':'questions',SCRIPT.name:'script','runtime.log':'log'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items() if (OUT/n).is_file()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json',status,msg)
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],flush=True)
    if status!='completed':
        raise RuntimeError(msg)


if __name__=='__main__':
    main()
