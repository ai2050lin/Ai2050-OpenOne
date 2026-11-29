"""Freeze and audit independent measures of perceived instance and naming consistency."""
import csv
import hashlib
import io
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import requests

from unaided_dual_target import TRAIN, TEST, ROOT, Client, digest, file_sha, lines, read, save, validate_plan, write_lines

OUT = TRAIN.parents[1] / 'unaided_consistency_norms_v1'
HERE = Path(__file__).resolve()
REV = 'a435b4e70b4992dc9b9edfa1b20c87c45b1ec10d'
REPO = 'https://github.com/judyseinkim/Intuitive-Theories-of-Color'
RAW = 'https://raw.githubusercontent.com/judyseinkim/Intuitive-Theories-of-Color/' + REV + '/'
NAMING = 'data/real object color naming/real_object_naming_color_only.csv'
COMBINED = 'data/real object inference/real_object_inf_allData_exp1_and_3.csv'
EARLY = 'data/real object inference/real_object_inf_allData_exp1.csv'
METHOD = 'unaided-human-instance-consistency.v1'
WHY = '将独立调查的物品命名份额与实例同色预期分开，在相同物名四种无档案问答上检验后者是否增加预测，并复核猕猴桃与硬币的评分歧义。'
RULES = dict(
    source='Pinned author files, colour trials only. Code 2 is paper experiment 1 (require agreement with its separate file); 3 is paper experiment 3. Keep experiments and populations separate. Missing fields/NA excluded, IDK and unusual terms retained. Term share and Simpson agreement use all up to three named terms. Separately report first colour counts and number of respondents. Never redistribute respondent rows or identifiers. Rating histogram and group median on 1..7, high share = rating 6 or 7. Public OSF/GitHub source; no explicit raw-data redistribution license established.',
    matches='Freeze case-insensitive exact noun matches between source and 3200/3201 discovery prompts. Use English questions only, 2 prior wordings x 2 required answer languages, 4 original cases per family. taxi cab vs taxi only a separate sensitivity example. No other fuzzy matches. Model outputs previously exposed, no new lockbox. Both parents use same snapshot and matching frame texts. No new GPU or interventions.',
    target='Four within-family neighbouring pairs among the four original cases: two switch answer language at fixed wording; two switch wording at fixed language. Primary Y = #same valid basic hue/4, invalid contributes 0. Separately show all four exact raw answers, missingness and conditional agreement among valid pairs. Do not treat pairs as independent. Show human measures by group, primary predictions use sighted group. Report notes for noun/part ambiguity; names can cue hue. Never pool experiments.',
    prediction='Fixed no-outcome predictors in [0,1]. Modal share m = largest named term count / all terms incl IDK. Category c = mean m of all unmatched source items of same study, group and author kind, omit taxi cab also. If no training peers, skip. Baseline B=(m+c)/2. Augmented A=(m+c+h)/3 with h=share rating 6 or 7. This definition tests one uncalibrated predictor; high-scale ordinal share is not literal probability of observed same colour. Require >=12 valid rating and naming respondents. Report term-share alone and kind alone as controls. Primary per-family gain |Y-B|-|Y-A|. Each experiment separately needs mean gain >=0.05 and a one-sided exact nonzero-family sign test at alpha .025 (two experiments), >=80% design power at 0.80 positive-family probability. No inferential claim if realised n too small or old behaviour gate failed. Source inputs and predictions sealed before joining any archived model output. Families selected independent of output.',
    materials='Prepare a matched food contrast carrot/spinach (paper experiment 3) and banana/strawberry (paper experiment 1). Test only whether each human reference is supported within the same question/group: share >=.75, >=12 judges for naming/rating, high rating share >=.75, distinct modal colours. Publish excluded examples too. Never count material as an unexposed family without independent identity evidence. Separate fruit skin/pulp, coin material/country/denomination and absence of part wording. Grades and fold rules frozen before answering.')


def freeze(token):
    history = read(OUT/'history.json')
    assert history['queries'][0]['total'] == 0
    p, other = (read(d/'protocol.json') for d in (TRAIN, TEST))
    for key in ('precision', 'model_snapshot', 'tokenizer_sha256', 'generation', 'capture'):
        assert p['acquisition'][key] == other['acquisition'][key]
    dependencies = {s.name:file_sha(s) for s in (HERE, HERE.with_name('unaided_consistency_review.py'))}
    plan = p | dict(title='无档案物名的跨实例颜色一致性与四次自由答色',objective=WHY,principle=RULES['target'],
        hypothesis='人类对两个实例同色的判断能在类别与命名份额以外预测模型复答的稳定性。',criteria=RULES['prediction'],
        alternatives='词义、物体部位、金属色、多色、指令语言、题型和参照调查不同均可影响结果。',execution_args=['analyse'],
        entrypoint_sha256=file_sha(HERE),analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(dependencies),scoring_sha256=digest(RULES),
        selection=dict(rules=RULES,source_commit=REV,sources=[NAMING,COMBINED,EARLY],parents=history['parents'],code=dependencies),
        required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    client=Client(token_file=token)
    pf=client.preflight(plan)
    save(OUT/'preflight.json',pf)
    parent=read(TRAIN/'closeout.json')['run']
    assert any(r['run_id']==parent and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    rec=client.start(pf,'unaided-consistency-'+digest(plan)[:19],'analysis_only',WHY,parent)
    save(OUT/'registration.json',rec)
    shutil.copyfile(HERE,OUT/'test.py')
    print(rec['id'],flush=True)


def aggregate():
    hashes={}
    def load(path):
        res=requests.get(RAW+quote(path),timeout=30)
        res.raise_for_status()
        hashes[path]=hashlib.sha256(res.content).hexdigest()
        return list(csv.DictReader(io.StringIO(res.content.decode('utf-8-sig'))))
    naming,combined,early=map(load,(NAMING,COMBINED,EARLY))
    def count_rows(rows):
        return Counter(tuple(sorted(r.items())) for r in rows)
    assert count_rows(early)==count_rows([r for r in combined if r['Experiment']=='2'])
    groups=defaultdict(lambda:dict(first=Counter(),terms=Counter(),ratings=Counter(),named_rows=0,rating_rows=0))
    def key(r):
        return (r['Experiment'],r['Group'],r['Kind'],r['Object'])
    def present(x):
        return x.strip() not in ('','NA')
    for rows,id_field in ((naming,'subjID'),([r for r in combined if r['TrialType']=='Color'],'Subject')):
        assert len(rows)==len({(key(r),r[id_field]) for r in rows})
    for r in naming:
        g=groups[key(r)]
        assert r['TrialType']=='Color'
        g['named_rows']+=1
        if present(r['color1']):g['first'][r['color1']]+=1
        g['terms'].update(r[k] for k in ('color1','color2','color3') if present(r[k]))
    for r in combined:
        if r['TrialType']!='Color':continue
        g=groups[key(r)]
        g['rating_rows']+=1
        if present(r['Rating']):
            assert r['Rating'] in list('1234567')
            g['ratings'][r['Rating']]+=1
    records=[]
    for (exp,group,kind,name),g in sorted(groups.items()):
        terms=g['terms'];ratings=g['ratings']
        nt=sum(terms.values());nr=sum(ratings.values())
        assert nr and nt
        m=max(terms.values())
        records.append(dict(name=name,experiment={'2':1,'3':3}[exp],file_experiment=exp,group=group,kind=kind,**g,
            n_first=sum(g['first'].values()),n_terms=nt,n_ratings=nr,modal=sorted(k for k,v in terms.items() if v==m),
            share=m/nt,high=(ratings['6']+ratings['7'])/nr,simpson=sum(v*(v-1) for v in terms.values())/(nt*(nt-1))))
    assert len(records)==108 and len({r['name'] for r in records})==54
    save(OUT/'author-source.json',dict(repository=REPO,commit=REV,sha256=hashes,osf='https://osf.io/2u7zn/',
        rights=RULES['source'],doi='10.1073/pnas.2020192118',raw_persisted=False,early_only_file_exact=True))
    save(OUT/'human-aggregate.json',records)
    return records


def seal():
    assert read(OUT/'registration.json')['id']
    human=aggregate()
    pool=[(d,q) for d in (TRAIN,TEST) for q in lines(d/'questions.jsonl') if q.get('ask','English')=='English']
    names={q['noun'] for d,q in pool}
    by_name={r['name']:r for r in human if r['group']=='S'}
    matched=set(by_name)&names
    predictions={}
    for name in sorted(matched|{'taxi'}):
        h=by_name['taxi cab' if name=='taxi' else name]
        others=[r['share'] for r in by_name.values() if r['name'] not in matched|{'taxi cab'} and
                (r['experiment'],r['kind'])==(h['experiment'],h['kind'])]
        assert others and min(h['n_first'],h['n_ratings'])>=12
        c=sum(others)/len(others)
        predictions[name]=dict(source=h['name'],exp=h['experiment'],kind=h['kind'],exact=name in matched,m=h['share'],h=h['high'],
            c=c,comparison_objects=len(others),baseline=(h['share']+c)/2,augmented=(h['share']+c+h['high'])/3)
    qrows=[q|dict(parent=read(d/'closeout.json')['run']) for d,q in pool if q['noun'] in predictions]
    assert all(sum(q['noun']==n for q in qrows)==4 for n in predictions)
    assert len({q['family_id'] for q in qrows})==len(predictions)
    save(OUT/'sealed-predictions.json',predictions)
    write_lines(OUT/'questions.jsonl',qrows)
    save(OUT/'seal.json',dict(predictions=file_sha(OUT/'sealed-predictions.json'),questions=file_sha(OUT/'questions.jsonl'),
        public_summary=file_sha(OUT/'human-aggregate.json'),exact=sorted(matched),separate_alias='taxi cab / taxi'))
    print('sealed exact objects',sorted(matched),'plus taxi sensitivity',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='analyse':
        from unaided_consistency_review import run
        run()
