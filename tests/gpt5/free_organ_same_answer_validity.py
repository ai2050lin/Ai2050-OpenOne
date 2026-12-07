"""In no-option recall, does a repeated spontaneous colour fit the flower or the fruit?"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import zipfile

import networkx as nx
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

import plant_organ_colour_communities as organ
from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    read, readback, save, snapshot, validate_plan, write_questions,
)
from white_source_shape_field_preflight import lines


HERE=Path(__file__).resolve().parent
OUT=HERE/'result/free_organ_same_answer_validity_v1'
RUN='free-organ-same-answer-validity-v1'
METHOD='free-organ-same-answer-validity.v1'
EXTRA=HERE/'result/routine-work/run-6e16j4ji'
COLORS=tuple(organ.COLORS)
HUES=(*COLORS,'grey')
RULE=('Open-only actual free generations; 22 original discovery, 22 held, 48 genus-disjoint supplemental, excluding '
      'duplicate anchors. No reports or options. Use same taxon, alias mode, frame and whole input except the single '
      'organ token, never the post-answer state. Remove explicit palette words in prompts or palette substrings in '
      'display names. Count prior flagged name cues separately. Flower and fruit must have disjoint documented sets. '
      'Primary pair: identical entire greedy token sequence through EOS, valid single colour for both, reference '
      'membership differs. Keep every other outcome and original output. Within-pair lexical length, genus, plant '
      'family, name, question and answer are fixed. Which organ actually lists the repeated answer? Compute per-colour '
      'final evidence as that alias-group score minus logsumexp of other ten, and D=evidence(fruit)-evidence(flower). '
      'Predict fruit if D>0. Ties score one half. These endpoint margins diagnose confidence after model computation; '
      'no forward prediction or physical truth inferred. Control: discovery common-name frame 0 only, Laplace prior '
      'for which organ lists each colour; most similar discovery display by trigram Jaccard on same mode among plants '
      'with that colour in either reference, average orientational labels over tied nearest neighbours, same genus '
      'forbidden. Do not feed target reference sets to the readouts. For each external cohort/mode/frame separately '
      'require >=8 eligible genera, >=3 observed hues, both reference orientations and >=.70 correct; >=.10 gain '
      'vs each baseline and exact one-sided win/loss sign test corrected x16 <=.05 for both comparisons. '
      'To nominate confidence as transferable require all 8 such panels. In originally held B39 panels that meet the '
      'behavioral gate, assess pre-MLP and pre plus previously frozen per-colour two-unit writes, 32 controls of equal '
      'size matched on discovery RMS A, RMS same-noun fruit-flower A change, activation frequency |A|>=.05 and '
      'down-column norm, each group mean rank discrepancy <=.05. Require >=.10 improvement in accuracy over pre and '
      'median matched votes with exact sign p*8<=.05 in all four panels. Supplemental 48 lack this B39 native MLP '
      'capture. Stop gated readout on shortage; zero GPU. Inventory maximum disjoint same-output, same-organ pairs '
      'between genera at equal name token count and within botanical family, frame and mode. No across-row pooling '
      'as independent evidence. Keep all comparison strata, counterpart shortages and failed cases.')


def register(cli):
    parents={}
    for work,names in [(organ.SRC,['protocol.json','questions.jsonl','case_results.jsonl','discovery-B39.npz','held-B39.npz','reference-facts.zip','name-cue-audit-plan.json']),
                       (EXTRA,['protocol.json','questions.jsonl','case_results.jsonl','source-facts.zip'])]:
        local=read(work/'server-receipt.json')
        remote=cli.request('/runs/'+local['run_id']+'/receipt?verify=true')
        assert remote['readback_verified']
        hashes={a['name']:a['sha256'] for a in remote['artifacts']}
        for n in names:assert file_sha(work/n)==hashes[n],n
        parents[work.name]=dict(run=local['run_id'],receipt=remote['receipt_sha256'],files={n:hashes[n] for n in names})
    rec=read(organ.OUT/'readback.json')
    remote=cli.request('/runs/'+rec['run_id']+'/receipt?verify=true')
    assert remote['readback_verified'] and remote['receipt_sha256']==rec['receipt_sha256']
    hashes={a['name']:a['sha256'] for a in remote['artifacts']}
    for n in ('groups.json','protocol.json'):assert file_sha(organ.OUT/n)==hashes[n]
    parents['groups']=dict(run=rec['run_id'],receipt=rec['receipt_sha256'],groups_sha=hashes['groups.json'])
    plan=read(organ.SRC/'protocol.json')
    old=read(EXTRA/'protocol.json')
    for field in ('model_snapshot','tokenizer_sha256','precision'):
        # The precision description can include capture-specific details; the two source contracts say BF16.
        if field=='precision':assert all('bf16' in p['acquisition'][field].lower() for p in (plan,old))
        else:assert plan['acquisition'][field]==old['acquisition'][field]
    assert plan['analysis']['selection']['choices']==old['analysis']['selection']['choices']
    assert file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    groups=read(organ.OUT/'groups.json')
    assert list(COLORS)==groups['colours'] and all(len(u)==2 for u in groups['communities'])
    spec=dict(rule=RULE,parents=parents,candidates=groups['communities'],palette=old['analysis']['selection']['choices'],
              known_hints=read(organ.SRC/'name-cue-audit-plan.json')['target_word_patterns'],seed=3731,
              template=file_sha(HERE/'free_organ_same_answer.html'),group_impl=file_sha(Path(organ.__file__)))
    plan.update(title='无选项自由回忆中，同株花果均答同色时能否识别哪一处符合资料',objective=RULE,criteria=RULE,
        principle='Within-plant paired reliability of one identical freely generated colour with independently archived organ reference sets.',
        hypothesis='The same emitted colour has stronger model evidence on the organ for which the species documentation lists it.',
        alternatives='Colour-specific organ prior, plant name similarity, general confidence, or insufficient matched same-output genera.',
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),code_sha256=file_sha(Path(__file__)),
                      required_artifact_roles=['questions','case_results','results','protocol','log','script','reproducibility']))
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        validate_plan(plan);pf=cli.preflight(plan)
        parent=parents[organ.SRC.name]['run']
        assert any(r['run_id']==parent and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','复用两套自由回答，控制同一物种、同句式和整个答案，预测哪一器官有资料依据。',parent))
    assert read(OUT/'protocol.json')['analysis']==plan['analysis']
    return spec


def fact_index(work):
    if work==organ.SRC:
        with zipfile.ZipFile(work/'reference-facts.zip') as z:
            records=list(map(json.loads,z.read('panel.jsonl').splitlines()))
        return {r['taxon']:(r['family'],r['url']) for r in records}
    with zipfile.ZipFile(work/'source-facts.zip') as z:
        records=[json.loads(z.read(n)) for n in z.namelist() if n.startswith('facts/') and n.endswith('.json')]
    result={}
    for r in records:
        family=r.get('gbif_match',{}).get('family')
        if not family:
            family=r.get('fields',{}).get('Family')
            if isinstance(family,list):family=family[0] if len(family)==1 else None
        result[r['taxon']]=(family,r['url'])
    return result


def parse(spec):
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    rows={};skipped=[];cohorts=defaultdict(set);templates=defaultdict(set)
    for work in (organ.SRC,EXTRA):
        facts=fact_index(work)
        scores={r['case_id']:r for r in lines(work/'case_results.jsonl')}
        for q in lines(work/'questions.jsonl'):
            task=q.get('task','colour' if work==EXTRA and q['part'] in ('flower','fruit') else None)
            if task!='colour' or q['cohort']=='anchor':
                skipped.append(dict(source=work.name,case_id=q['case_id'],reason='identity prompt' if task!='colour' else 'duplicate anchor'));continue
            cid=q['case_id'];r=scores[cid]
            assert r['answers']==q['answers'] and q.get('card') is None and not q.get('options')
            template=q['prompt'].replace('\nPlant: '+q['display']+'.','\nPlant: <plant>.').replace('\nOrgan: '+q['part']+'.','\nOrgan: <organ>.')
            if work==organ.SRC:templates[q['frame']].add(template)
            else:assert template in templates[q['frame']]
            assert q['mode'] in ('common','latin') and q['part'] in ('flower','fruit')
            enc=tok.encode(q['actual_input'],add_special_tokens=False)
            assert enc.ids==q['input_ids'] and q['actual_input'].count(q['prompt'])==1
            begin=q['actual_input'].index('\nPlant: ')+len('\nPlant: ');end=begin+len(q['display'])
            assert q['actual_input'][begin:end]==q['display']
            namepos=[j for j,(lo,hi) in enumerate(enc.offsets) if lo<end and hi>begin]
            raw=r.get('generated_ids',r.get('generated'));first=r.get('first_token_id',r.get('first'))
            assert raw and raw[0]==first
            word=r['output'].strip().lower().replace('grey','gray')
            s=r.get('color_scores',r.get('scores'))
            assert len(s)==11 and np.isfinite(s).all()
            value=bool(r.get('valid',r.get('format_ok',False)) and r['eos'] and word in COLORS)
            allowed=word in q['answers']
            assert q['noun'] in facts and facts[q['noun']][1]==q['source']
            cue=[w for w in HUES if re.search(r'\b'+w+r'\b',q['prompt'],re.I) or w in q['display'].lower()]
            cohort=q['cohort']
            key=(cohort,q['family_id'],q['mode'],q['frame'],q['part'])
            assert key not in rows
            cohorts[cohort].add(q['family_id'])
            rows[key]=dict(case_id=cid,actual_input=q['actual_input'],input_ids=q['input_ids'],prompt=q['prompt'],noun=q['noun'],
                genus=q['family_id'],family=facts[q['noun']][0],display=q['display'],gbif=q['gbif'],source=q['source'],scores=s,
                first=first,generated=raw,answer=r['output'],word=word,valid=value,listed=allowed,refs=q['answers'],length=len(namepos),
                hints=[h for h in spec['known_hints'] if h in q['display'].lower()],explicit_hues=cue,cohort=cohort,mode=q['mode'],frame=q['frame'],part=q['part'])
    assert {k:len(v) for k,v in cohorts.items()}=={'discovery':22,'held':22,'new':48} and len(set.union(*cohorts.values()))==92
    assert len(rows)==736
    write_questions(OUT/'questions.jsonl',rows.values())
    write_questions(OUT/'excluded-source-entries.jsonl',skipped)
    return rows


def evidence(scores,c):
    return float(scores[c]-logsumexp(np.delete(scores,c)))


def trigrams(s):
    s=' '+s.casefold()+' '
    return {s[i:i+3] for i in range(max(1,len(s)-2))}


def get_pairs(rows):
    pairs=[]
    for key,q in rows.items():
        if key[-1]!='flower':continue
        f=rows[key[:-1]+('fruit',)]
        a,b=q['input_ids'],f['input_ids']
        differences=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
        assert len(differences)==1 and q['prompt'].replace('\nOrgan: flower.','\nOrgan: fruit.')==f['prompt']
        assert q['gbif']==f['gbif'] and not set(q['refs'])&set(f['refs'])
        same=q['generated']==f['generated'] and q['answer']==f['answer']
        valid=q['valid'] and f['valid']
        why=('explicit_colour_in_prompt_or_name' if q['explicit_hues'] or f['explicit_hues'] else 'invalid_or_noncolour' if not valid else
             'different_generated_answers' if not same else 'same_answer_outside_both_references' if not(q['listed'] or f['listed']) else 'eligible')
        pair={k:q[k] for k in ('cohort','genus','display','family','length','hints','mode','frame','source')}
        pair.update(rows=[q['case_id'],f['case_id']],prompts=[q['prompt'],f['prompt']],positions=[len(a)-1,len(b)-1],
            changed_position=differences[0],answers=[q['answer'],f['answer']],first=[q['first'],f['first']],refs=[q['refs'],f['refs']],
            listed=[q['listed'],f['listed']],palette_scores=[q['scores'],f['scores']],same_generated=same,reason=why,word=q['word'] if same and valid else None,
            actual_fruit=int(f['listed']) if why=='eligible' else None,baseline={},measured=None)
        if same and valid:
            c=COLORS.index(q['word']);ev=[evidence(r['scores'],c) for r in (q,f)]
            pair['measured']=dict(flower=ev[0],fruit=ev[1],delta=ev[1]-ev[0])
        pairs.append(pair)
    return pairs


def baselines(pairs):
    # All eleven counterfactual colour labels are available to this reference-based discovery prior.
    trains=[r for r in pairs if r['cohort']=='discovery' and r['frame']==0 and r['reason']!='explicit_colour_in_prompt_or_name']
    for q in pairs:
        if q['reason']!='eligible':continue
        c=q['word']
        def neighbors(mode):
            return [r for r in trains if r['genus']!=q['genus'] and r['mode']==mode and any(c in s for s in r['refs'])]
        base=neighbors('common');near=neighbors(q['mode'])
        prior=(1+sum(c in r['refs'][1] for r in base))/(2+len(base))
        qa=trigrams(q['display'])
        scores=[len(qa&trigrams(r['display']))/len(qa|trigrams(r['display'])) for r in near]
        winners=[r for r,v in zip(near,scores) if v==max(scores)] if near else []
        lex=np.mean([c in r['refs'][1] for r in winners]) if winners else prior
        q['baseline']=dict(organ_prior=float(prior)-.5,lexical=float(lex)-.5,neighbors=[r['genus'] for r in winners])


def acc(delta,y):
    return .5 if delta==0 else float((delta>0)==bool(y))


def compare(a,b,mult):
    x=np.asarray(a)-b
    n=int((x!=0).sum());win=int((x>0).sum())
    p=min(1.,mult*binomtest(win,n,.5,alternative='greater').pvalue) if n else 1.
    return dict(wins=win,non_ties=n,gain=float(x.mean()),adjusted_p=p,passed=bool(x.mean()>=.1 and p<=.05))


def behavior(pairs):
    result={}
    for cohort in ('held','new'):
        for mode in ('common','latin'):
            for frame in (0,1):
                panel=[r for r in pairs if (r['cohort'],r['mode'],r['frame'])==(cohort,mode,frame)]
                yes=[r for r in panel if r['reason']=='eligible']
                counts=dict(Counter(r['reason'] for r in panel))
                shape=len(yes)>=8 and len({r['word'] for r in yes})>=3 and len({r['actual_fruit'] for r in yes})==2
                vals=[acc(r['measured']['delta'],r['actual_fruit']) for r in yes]
                comp={k:compare(vals,[acc(r['baseline'][k],r['actual_fruit']) for r in yes],16) for k in ('organ_prior','lexical')} if yes else {}
                acc0=float(np.mean(vals)) if yes else None
                result[f'{cohort}/{mode}/{frame}']=dict(n=len(panel),eligible=len(yes),categories=counts,
                    hues=dict(Counter(r['word'] for r in yes)),fruit_true=sum(r['actual_fruit'] for r in yes),
                    hints=sum(bool(r['hints']) for r in yes),accuracy=acc0,comparisons=comp,capacity=shape,
                    passed=bool(shape and acc0>=.7 and all(v['passed'] for v in comp.values())))
    return result


def pair_inventory(rows):
    capacity={}
    for c in ('held','new'):
        for mode in ('common','latin'):
            for f in (0,1):
                for part in ('flower','fruit'):
                    qs=[q for q in rows.values() if (q['cohort'],q['mode'],q['frame'],q['part'])==(c,mode,f,part) and q['valid'] and not q['explicit_hues']]
                    candidates=[]
                    for i,q in enumerate(qs):
                        for s in qs[i+1:]:
                            if q['genus']==s['genus'] or q['listed']==s['listed'] or q['generated']!=s['generated'] or q['answer']!=s['answer']:continue
                            candidates.append((q,s))
                    stages={}
                    for stage in ('same_answer','also_length','also_botanical_family'):
                        graph=nx.Graph()
                        for q,s in candidates:
                            if stage!='same_answer' and q['length']!=s['length']:continue
                            if stage=='also_botanical_family' and (not q['family'] or q['family']!=s['family']):continue
                            graph.add_edge(q['case_id'],s['case_id'])
                        m=nx.max_weight_matching(graph,maxcardinality=True)
                        stages[stage]=dict(edges=graph.number_of_edges(),maximum_disjoint=len(m),pairs=sorted(sorted(e) for e in m))
                    capacity[f'{c}/{mode}/{f}/{part}']=dict(**stages,unknown_family=sum(not q['family'] for q in qs))
    return capacity


def neuron_checks(pairs,panels,spec,rows):
    admitted={key for key,p in panels.items() if key.startswith('held/') and p['passed']}
    if not admitted:
        return dict(status='not_run',reason='No original-B39 evaluation panel passed the frozen behavioral gate.',
                    other_cohort='The 48-genus recording contains residuals but lacks native B39 postattention and MLP products.')
    assert snapshot(MDL)==read(organ.SRC/'protocol.json')['acquisition']['model_snapshot']
    model=organ.Readout(spec['palette'])
    with np.load(organ.SRC/'discovery-B39.npz') as z:
        ids={s:i for i,s in enumerate(z['ids'].tolist())}
        fit=[r for r in pairs if r['cohort']=='discovery' and r['mode']=='common' and r['frame']==0 and r['reason']!='explicit_colour_in_prompt_or_name']
        ix=np.array([[ids[s] for s in r['rows']] for r in fit])
        a=organ.unpack(z['a'][ix])
    rank=rankdata(np.stack([np.sqrt(np.mean(a**2,axis=(0,1))),np.sqrt(np.mean((a[:,1]-a[:,0])**2,axis=0)),
                            (abs(a)>=.05).mean(axis=(0,1)),np.linalg.norm(model.down,axis=0)],axis=1),axis=0)/a.shape[-1]
    sets=[]
    gaps=[]
    rng=np.random.default_rng(spec['seed'])
    for units in spec['candidates']:
        pool=np.setdiff1d(np.arange(len(rank)),units)
        near=[pool[np.lexsort((pool,((rank[pool]-rank[u])**2).sum(1)))[:32]] for u in units]
        control=[]
        for _ in range(32):
            group=[]
            for ids in near:group.append(int(rng.choice([x for x in ids if x not in group][:8])))
            control.append(group);gaps.append(float(abs(rank[units]-rank[group]).mean(0).max()))
        sets.append([units,*control])
    save(OUT/'control-freeze.json',dict(groups=sets,worst_mean_rank_gap=max(gaps)))
    if max(gaps)>.05:return dict(status='not_run',reason='New discovery control matching exceeded .05.',worst_rank_gap=max(gaps))
    with np.load(organ.SRC/'held-B39.npz') as z:
        ix={s:i for i,s in enumerate(z['ids'].tolist())}
        acts=organ.unpack(z['a']);post=organ.unpack(z['post'])
    completed={}
    for key in sorted(admitted):
        selected=[r for r in pairs if f"{r['cohort']}/{r['mode']}/{r['frame']}"==key and r['reason']=='eligible']
        accuracy=[]
        for r in selected:
            flower,fruit=[ix[s] for s in r['rows']]
            c=COLORS.index(r['word'])
            def contrast(state):
                scores=model.scores(state)
                return evidence(scores[1],c)-evidence(scores[0],c)
            take=[flower,fruit];p=post[take];a=acts[take]
            base=contrast(p);d=[contrast(p+a[:,u]@model.down[:,u].T) for u in sets[c]]
            matched=float(np.median([acc(v,r['actual_fruit']) for v in d[1:]]))
            r['native_b39']=dict(units=sets[c][0],pre=base,with_writers=d[0],control_deltas=d[1:],a=a[:,sets[c][0]].tolist())
            accuracy.append([acc(d[0],r['actual_fruit']),acc(base,r['actual_fruit']),matched])
        score=np.asarray(accuracy).T
        tests=[compare(score[0],v,8) for v in score[1:]]
        completed[key]=dict(n=len(selected),tests=tests,passed=all(v['passed'] for v in tests))
    return dict(status='computed_admitted_panels',panels=completed,passed=len(completed)==4 and all(v['passed'] for v in completed.values()))


def main():
    checked_dir(OUT,128*2**20,operation='无色词选项同株同答与资料颜色复核')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'));return
    spec=register(cli)
    rows=parse(spec)
    pairs=get_pairs(rows)
    baselines(pairs)
    panels=behavior(pairs)
    with threadpool_limits(limits=4):neurons=neuron_checks(pairs,panels,spec,rows)
    limits=pair_inventory(rows)
    write_questions(OUT/'case_results.jsonl',pairs)
    save(OUT/'same-organ-capacity.json',limits)
    conclusion=dict(source_questions=len(rows),pairs=len(pairs),panels=panels,all_behavior_passed=all(v['passed'] for v in panels.values()),
                    distinct_eligible={s:len({r['genus'] for r in pairs if r['cohort']==s and r['reason']=='eligible'}) for s in ('discovery','held','new')},
                    neural=neurons,gpu_seconds=0,scope='Matched free-answer confidence relative to archived source descriptions, previously exposed plant panels.',
                    missing='No same-prompt shape task or copying arm in these two plant recordings; the supplemental cohort lacks B39 G/U/A.')
    save(OUT/'conclusion.json',conclusion)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(HERE/'free_organ_same_answer.html').read_text(encoding='utf8')
    payload=json.dumps(dict(colors=COLORS,rows=pairs),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (OUT/'same-answer-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload),encoding='utf8')
    (OUT/'runtime.log').write_text(f'736 authentic free generations, 368 within-plant pair records. Primary panels passed {sum(p["passed"] for p in panels.values())}/8. Neural status {neurons["status"]}. No GPU.\n',encoding='utf8')
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'centre-search.json':'reproducibility','registration.json':'reproducibility','preflight.json':'reproducibility',
           'same-organ-capacity.json':'reproducibility','excluded-source-entries.jsonl':'reproducibility','runtime.log':'log','same-answer-3d.html':'derived'}
    if (OUT/'control-freeze.json').exists():files['control-freeze.json']='reproducibility'
    for p in (Path(__file__),Path(organ.__file__),HERE/'free_organ_same_answer.html'):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    rec=cli.submit(RUN,OUT/'archive-files.json','completed','保留所有题目、同株一对一错的完整回答、颜色置信度、缺件与门控结果。')
    readback(center,OUT,RUN,rec)
    print('Artifacts verified',len(rec['artifacts']),flush=True)


if __name__=='__main__':main()
