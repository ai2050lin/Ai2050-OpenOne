"""Retrospective matched-trial design. Only historical colours enter the matching routine."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from itertools import combinations
from math import comb
from pathlib import Path
import json
import random
import re
import shutil
import sys
import unicodedata

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import OUT,PARENT,FEAS,read
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from real_object_color_material import write_lines

ENTRY=ROOT/'tests/gpt5/fruit_history_match.py'
DEST=OUT/'matching'
OLD=OUT.parent/'produce_state_colour_v1'
STAGES=('discovery','confirm','reserve')
MIN_PAIRS=24
RULE=dict(source='Reuse decoded CGN observation rows, earliest year strictly before both target years for both cards; choose the latest eligible historical year of the same accession. A last year with multiple mature hues is ambiguous; never resolve with the future observation. Keep physical counterexamples. Only released passport names, accession, crop, trial, date, current immature colour and earlier outcomes enter matching; do not select by later mature hue. The published archive and aggregate results have already been seen. New model inputs and a held split do not constitute independent field observations.',
    entities='Exclude all accessions previously reserved for Phase 3144, plus identical normalized meaningful cultivar names. Treat unnamed material as accession-only. Distinct accessions, known exact-name aliases and current trial identifiers cannot cross the three splits. Genetic pedigrees unknown. Target IDs must be CGN plus five digits. Record which historical trial supplied each colour.',
    matching='Compare within one crop and the same current early colour; retain only distinct prior mature hues. Prefer targets in the same present trial. If insufficient, allow separate trials in the same split whose two source dates both precede both target dates. Assign trial IDs to thirds with fixed digest and select at most 24 evidence pairs per split without replacing an entity; 20 fixed greedy attempts maximizing supported discovery+confirm, number of independent current trials then balanced coverage and same-trial fraction. The algorithm never reads future hues to pick pairs. Report raw opportunities separately from realizable matches including alternative within-trial-only design. Cap applies to the proposed GPU panel, not the source census.',
    gate='A confirmatory pair panel needs at least 24 distinct pairs in discovery and 24 in confirm, >=6 distinct current trials in each. Compare against 0.5 using 1-sided exact binomial alpha .025 at true rate .80; report nominal power, cluster limitations and how many pairs would be needed for independent mechanistic lockbox. If insufficient, identify limiting cells and do not infer generalization; a descriptive pilot alone cannot authorize mechanism tests. If reserve inadequate, require new disjoint path-validation trials.',
    physical='After selection report both historical retrieval targets and actual mature hues in later trials. Compare using own latest history vs using the other history and catalogue crop-plus-early forecast, count both correct and all counterexamples; these descriptive, deliberately contrast-enriched estimates do not measure Qwen or population accuracy.')

def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def alias(name):
    text=unicodedata.normalize('NFKC',name or '').casefold()
    name=' '.join(re.findall(r'[^\W_]+',text))
    return '' if name in ('','unknown','landrace','local','selection','cultivar','unnamed') else name

def exact_power(n,p=.8):
    for cutoff in range(n+1):
        if sum(comb(n,j)*.5**n for j in range(cutoff,n+1))<=.025:
            return dict(n=n,cutoff=cutoff,power=sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(cutoff,n+1)))
    return dict(n=n,cutoff=None,power=0.)

def opportunities(options):
    parts=defaultdict(list)
    for r in options:parts[r['stage'],r['crop'],r['early']].append(r)
    edges={st:[] for st in STAGES}
    for (st,_,_),items in parts.items():
        for a,b in combinations(items,2):
            if a['id']==b['id'] or a['alias']==b['alias'] or a['prior']==b['prior']:continue
            if max(a['prior_year'],b['prior_year'])>=min(a['year'],b['year']):continue
            edges[st].append((a,b))
    return edges

def select(edges,within):
    best=None
    for attempt in range(20):
        rng=random.Random(314500+attempt)
        pool={}
        for st in STAGES:
            candidates=[p for p in edges[st] if not within or p[0]['experiment']==p[1]['experiment']]
            rng.shuffle(candidates)
            candidates.sort(key=lambda p:p[0]['experiment']!=p[1]['experiment'])
            pool[st]=candidates
        used=set();chosen={k:[] for k in STAGES};trials={k:set() for k in STAGES}
        for _ in range(MIN_PAIRS):
            for st in STAGES:
                available=[p for p in pool[st] if not any(x['alias'] in used or x['id'] in used for x in p)]
                if not available:continue
                pair=min(available,key=lambda p:(len(trials[st])<6 and not ({x['experiment'] for x in p}-trials[st]),p[0]['experiment']!=p[1]['experiment']))
                chosen[st].append(pair)
                for x in pair:used.update((x['id'],x['alias']));trials[st].add(x['experiment'])
        score=(min(len(chosen[s]) for s in STAGES[:2]),min(min(len(trials[s]),6) for s in STAGES[:2]),
               sum(len(p) for p in chosen.values()),sum(min(len(t),6) for t in trials.values()),sum(a['experiment']==b['experiment'] for p in chosen.values() for a,b in p))
        if best is None or score>best[0]:best=(score,chosen)
    return best[1]

def measure():
    records=rows(PARENT/'questions.jsonl');past=defaultdict(list)
    for r in records:past[r['id']].append(r)
    baseline={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    catalog={r['id']:r for r in rows(OLD/'accessions.jsonl')};panel=read(OLD/'panel.json')
    oldids={r['id'] for r in panel};oldaliases={alias(r['name']) for r in panel if alias(r['name'])}
    opts=[];reasons=Counter();cases=[]
    for r in records:
        key=r['id'];c=r['crop'];name=alias(catalog[key]['name']);ref=baseline[r['case_id']]
        histories=[h for h in past[key] if h['year']<r['year']]
        last=max((h['year'] for h in histories),default=None)
        prior=sorted((h for h in histories if h['year']==last),key=lambda h:h['experiment'])
        colors={h['late']['colour'] for h in prior}
        reason=next((m for cond,m in [(not prior,'no earlier year'),(key in oldids or name in oldaliases,'previously reserved ID/name'),(len(colors)!=1,'ambiguous earlier year'),(not re.fullmatch('CGN[0-9]{5}',key),'ID format'),(bool(ref.get('missing')),'insufficient crop history')] if cond),None)
        item=dict(case_id=r['case_id'],id=key,crop=c,early=r['early']['colour'],experiment=r['experiment'],year=r['year'],alias=name or key,missing=reason)
        if not reason:
            st=STAGES[int(digest('trial-split-3145/'+r['experiment'])[:12],16)%3]
            item.update(stage=st,prior=next(iter(colors)),prior_year=last,prior_rows=[h['case_id'] for h in prior],crop_prior=ref['early_crop'])
            opts.append(item)
        else:reasons[reason]+=1
        cases.append(item)
    edges=opportunities(opts);panels=select(edges,False);narrow=select(edges,True)
    manifest=[]
    for st,ps in panels.items():
        for a,b in ps:
            manifest.append(dict(id=digest([st,a['case_id'],b['case_id']])[:16],stage=st,members=[a,b]))
    before=digest(manifest)
    save(DEST/'pairs-before-outcomes.json',manifest)
    # The matcher has returned. Only now join the actual later colours to the proposed panel.
    panelsum={};details=[]
    for st in STAGES:
        p=[pair for pair in manifest if pair['stage']==st];count=Counter();color=Counter()
        for pair in p:
            members=pair['members']
            for x,y in (members,members[::-1]):
                observed=baseline[x['case_id']]['target'];color[x['prior']]+=1
                count.update(dict(own=int(observed==x['prior']),wrong=int(observed==y['prior']),crop=int(observed==x['crop_prior'])))
                details.append(dict(pair=pair['id'],stage=st,id=x['id'],case_id=x['case_id'],actual=observed,own=x['prior'],other=y['prior'],crop=x['crop_prior']))
        trials={v['experiment'] for pair in p for v in pair['members']}
        panelsum[st]=dict(pairs=len(p),trials=sorted(trials),opportunities=len(edges[st]),within_only=len(narrow[st]),same_trial=sum(a['experiment']==b['experiment'] for a,b in panels[st]),prior_colors=color,hits=count,nominal=exact_power(len(p)),eligible=len(p)>=MIN_PAIRS and len(trials)>=6)
    write_lines(DEST/'case_results.jsonl',cases);write_lines(DEST/'later-trials.jsonl',details)
    return dict(source_n=len(records),usable_targets=len(opts),reasons=reasons,panel_sha=before,panels=panelsum,
                adequate=all(panelsum[s]['eligible'] for s in STAGES[:2]),mechanism_reserve=panelsum['reserve']['eligible'])

def run(token):
    checked_dir(DEST,96*2**20,operation='登记已有观测的配对功效分析')
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    parent=h['parents'][PARENT.name];client=Client(token_file=token)
    p=read(PARENT/'protocol.json')
    for n,sha in parent['objects'].items():assert file_sha(PARENT/n)==sha
    acq=read(OLD/'plan.json')['analysis']['selection']['files']
    for n in ('panel.json','accessions.jsonl'):assert file_sha(OLD/n)==acq[n]
    plan=p|dict(title='同作物同未熟色的真实品系能否配成独立历史对照：跨试验容量与预测',objective='在后年真值不参与选择的条件下，估计能区分按身份读取历史和按作物猜色的样本与试验数量。',hypothesis='既有真实观测包含不同历史色而作物、早期色匹配的独立对象对。',principle=RULE['matching'],criteria=RULE['gate'],alternatives='少数试验、主体别名或同年泄漏会夸大有效样本；同材料也可能在后来试验变色。',
        entrypoint_sha256=file_sha(ENTRY),analysis=dict(method_version=FEAS,selection=RULE|dict(earlier=parent,source_hashes=acq,source_script=file_sha(ROOT/'tests/gpt5/fruit_history_sources.py')),code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results']))
    validate_plan(plan);save(DEST/'protocol.json',plan)
    pf=client.preflight(plan);save(DEST/'preflight.json',pf);rid='fruit-history-material-'+digest(plan)[:20]
    reg=client.start(pf,rid,'analysis_only','复用同一批历史观测，新增跨试验身份配对、候选数以及正确和错配历史的对照。',parent['run']);save(DEST/'registration.json',reg)
    shutil.copyfile(PARENT/'questions.jsonl',DEST/'questions.jsonl')
    shutil.copyfile(ENTRY,DEST/'test.py');shutil.copyfile(OUT/'history.json',DEST/'history.json')
    with (DEST/'output.log').open('w',encoding='utf8') as log:
        def record(msg):print(datetime.now(timezone.utc).isoformat(),msg,file=log,flush=True)
        record('Registered original case observations before matching: '+rid)
        try:result=dict(state='completed',run=rid,**measure())
        except Exception as exc:result=dict(state='failed',run=rid,error=repr(exc))
        record(json.dumps(result,ensure_ascii=False))
    save(DEST/'conclusion.json',result)
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','test.py':'script','protocol.json':'protocol','preflight.json':'reproducibility','output.log':'log','history.json':'reproducibility','conclusion.json':'results','later-trials.jsonl':'derived','pairs-before-outcomes.json':'derived'}
    save(DEST/'manifest.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items() if (DEST/n).is_file()]))
    ack=client.submit(rid,DEST/'manifest.json',result['state'],'跨年份同作物异色配对、可用独立试验与匹配后的现实预测。')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    if result['state']!='completed':raise RuntimeError(result['error'])
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':run(sys.argv[1])
