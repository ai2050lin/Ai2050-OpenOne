"""Verify the EAT forward counts and run the fixed human-prior comparison when admissible."""
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, unquote
import gzip
import json
import re
import shutil
import sys

import human_free_association_colour as old
from human_free_association_colour import TRAIN, TRANSFER, MIXTURE, WORDS, MODEL, Client, checked_dir, read, save, file_sha, lines, digest, validate_plan, normal

ENTRY=Path(__file__).resolve()
D=old.D.parent/'eat_association_reference_v1'
TITLE='爱丁堡第一联想在固定模型答色预测中的独立复核'
METHOD='human-eat-discrete-association-colour-prior.v1'
WHY='在 USF 覆盖不足后，以独立 EAT 单次自由联想验证固定颜色条件预测的增量，并保留人群、词义和覆盖差异。'
FILE='eat.nt.gz'
SHA='0a4acf321ddee744c00a767814a89aac47bea74e57c926f24ed231396f49e6b7'
PAPER='https://joernhees.github.io/associations/'
THESIS='https://kluedo.ub.rptu.de/frontdoor/deliver/index/docId/5430/file/dissertation_hees_2018.pdf'
NORM='https://norare.clld.org/contributions/Kiss-1973-EAT'
V='https://w3id.org/associations/vocab#'
LABEL='http://www.w3.org/2000/01/rdf-schema#label'
BASIC='black blue brown gray green orange pink purple red white yellow'.split()
RULE=old.RULE | dict(
 source='Use the Hees et al. publicly published RDF representation of Kiss et al. collected 1968–71. Confirm literal cue-to-response direction; no DBpedia remapping. Infer per-cue denominator from integer count / decimal frequency with absolute quotient tolerance .0006, common across all rows. Counts include printed singleton edges. An absent target gives a measured count of zero only for the exact coded response string when the cue denominator is fully accounted for; otherwise missing entries retained as partial coverage and all compatible missing counts remain bounded by N minus the sum. Absent cues give no predictor. Public scientific release, no separate redistribution grant located. Original graph and published individual word counts stay local; archive derived statistics and code only.',
 inclusion=old.RULE['inclusion']+' An eligible EAT cue additionally requires unique direct cue identity with agreement between explicit RDF term IDs and decoded text, complete denominator. Missing response strings are retained as literal coding boundaries, not zero in additional spellings.',
 sensitivity='Add at most one to each currently absent target spelling, limited by original denominator deficit; with fully accounted literal codes the deficit is zero. No human probability is imputed for missing cues; old unsupported or excluded model pairs stay missing.',
 secondary=old.RULE['secondary']+' Only basic-colour panel is confirmatory. Constrained raw association feature uses pooled observed count per tested lexical item, not normed scores over every output token.',
)


def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'],flush=True)
    checked_dir(D,2**30,operation=TITLE)
    assert file_sha(D/FILE)==SHA==read(D/'source-preview.json')['sha256']
    c=Client(token_file=token)
    search=[]
    for field,term in [('method',METHOD),('q','Edinburgh Associative Thesaurus'),('q','EAT 爱丁堡'),('q','人类第一联想')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        search.append(dict(field=field,term=term,total=v['total'],runs=[r['id'] for r in v['items']]))
    assert not search[0]['total']
    previous=read(old.D/'closeout.json')
    r=c.request('/runs/'+previous['run']+'/receipt?verify=true')
    expected={a['name']:a['sha256'] for a in r['artifacts']}
    files=('history.json','coverage.json','source-audit.json','validation.json','protocol.json')
    assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==previous['receipt']
    assert all(file_sha(old.D/n)==expected[n] for n in files)
    parents={}
    for folder,record in read(old.D/'history.json')['parents'].items():
        rec=c.request('/runs/'+record['run']+'/receipt?verify=true')
        assert rec['receipt_sha256']==record['receipt'] and rec['readback_verified'] and not rec['missing_core_roles']
        archived={a['name']:a['sha256'] for a in rec['artifacts']}
        assert all(archived[n]==val==file_sha(D.parent/folder/n) for n,val in record['files'].items())
        parents[folder]=record
    save(D/'history.json',dict(search=search,source=read(D/'source-preview.json'),previous=dict(receipt=previous['receipt'],
        id=previous['run'],files={n:expected[n] for n in files}),parents=parents,research_goal=WHY))
    shutil.copyfile(TRANSFER/'questions.jsonl',D/'questions.jsonl')
    seal=dict(rules=RULE,source=SHA,source_preview=file_sha(D/'source-preview.json'),history=file_sha(D/'history.json'),
              tokeniser=file_sha(MODEL/'tokenizer.json'),questions=file_sha(D/'questions.jsonl'),
              parent_script=file_sha(old.ENTRY),scoring=file_sha(ENTRY.with_name('eat_association_score.py')),
              loader=file_sha(ENTRY.with_name('full_request_shift_score.py')))
    save(D/'freeze.json',seal)
    base=read(TRANSFER/'protocol.json')
    code=file_sha(ENTRY)
    plan=base|dict(title=TITLE,objective=WHY,principle='从独立人类有向第一联想重算词级先验，对同一历史预测问题检查三项增量。',
        hypothesis='在固定色词分布上，先验可提高同物色词预测，超过共同问色分布、模型自身及错名对照。',
        alternatives='分母缺失、同物异名、词义歧义、语代、人类一般联想与实物知识不同。',
        criteria=RULE['primary'],entrypoint_sha256=code,execution_args=['coverage','fit','evaluate'],
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=seal['scoring'],
         selection=dict(rules=RULE,freeze=file_sha(D/'freeze.json')),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pf=c.preflight(plan)
    save(D/'preflight.json',pf)
    p=parents[TRANSFER.name]['run']
    assert any(m['run_id']==p and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'eat-assoc-'+digest(plan)[:18],'analysis_only',WHY,p)
    save(D/'registration.json',reg)
    shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],flush=True)


def verify():
    plan=read(D/'protocol.json');f=read(D/'freeze.json')
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and digest(plan)==read(D/'preflight.json')['plan_sha256']
    assert read(D/'registration.json')['state']=='running'
    assert file_sha(D/'freeze.json')==plan['analysis']['selection']['freeze']
    assert file_sha(D/'history.json')==f['history'] and file_sha(D/'source-preview.json')==f['source_preview']
    assert file_sha(D/'questions.jsonl')==f['questions'] and file_sha(D/FILE)==f['source']
    assert file_sha(MODEL/'tokenizer.json')==f['tokeniser'] and file_sha(old.ENTRY)==f['parent_script']
    assert file_sha(ENTRY.with_name('eat_association_score.py'))==f['scoring']
    assert file_sha(ENTRY.with_name('full_request_shift_score.py'))==f['loader']
    for folder,r in read(D/'history.json')['parents'].items():
        assert all(file_sha(D.parent/folder/n)==v for n,v in r['files'].items())
    return f


def labels_and_tokens(questions):
    from tokenizers import Tokenizer
    extra=read(WORDS/'lexicons.json')['groups']
    groups={'basic':{k:[k,'grey'] if k=='gray' else [k] for k in BASIC},
            **{pool:{word:[word] for word in pool_words} for pool,pool_words in extra.items()}}
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tokens={}
    for group,choices in groups.items():
        records={}
        for label,forms in choices.items():
            ids=set()
            for form in forms + ([w.title() for w in forms] if group=='basic' else []):
                token=tk.encode(form,add_special_tokens=False).ids
                assert len(token)==1,(label,form)
                assert all(tk.encode(q['actual_input']+form,add_special_tokens=False).ids==q['input_ids']+token for q in questions)
                ids.add(token[0])
            records[label]=sorted(ids)
        assert len(set(sum(records.values(),[])))==sum(map(len,records.values()))
        tokens[group]=records
    return groups,tokens


def term(uri):
    endpoint='#term='
    assert endpoint in uri
    return unquote(uri.split(endpoint,1)[1])


def read_graph(wanted):
    rdf={}
    observed=defaultdict(set)
    terms={}
    with gzip.open(D/FILE,'rt',encoding='utf8') as stream:
        for line in stream:
            if line.lstrip().startswith('#'):continue
            match=re.fullmatch(r'<([^>]+)> <([^>]+)> (.*) \.\s*',line)
            if match is None:continue
            subject,predicate,obj=match.groups()
            if predicate==LABEL and '#term=' in subject and normal(term(subject)) in wanted:
                terms[term(subject)]=json.loads(obj.rsplit('@',1)[0])
            if not predicate.startswith(V) or '#stimulus=' not in subject:continue
            fields=subject.split('#stimulus=',1)[1].split('&response=',1)
            if len(fields)!=2:continue
            cue,target=map(unquote,fields)
            if normal(cue) in wanted:
                observed[normal(cue)].add(cue)
                rdf.setdefault((cue,target),{})[predicate.removeprefix(V)]=obj
    aggregates=defaultdict(dict)
    denoms=defaultdict(set)
    problems=defaultdict(Counter)
    witness=[]
    for (cue,response),attrs in rdf.items():
        if set(attrs)!=set(('stimulus','response','count','frequency')):
            problems[cue]['incomplete edge']+=1
            continue
        if term(attrs['stimulus'][1:-1])!=cue or term(attrs['response'][1:-1])!=response:
            problems[cue]['edge identity mismatch']+=1
            continue
        count=int(json.loads(attrs['count'].split('^^')[0]))
        f=float(json.loads(attrs['frequency'].split('^^')[0]))
        if count<=0 or f<=0:
            problems[cue]['nonpositive count or frequency']+=1
            continue
        N=round(count/f)
        if N<1 or N<count or abs(count/N-f)>.0006:
            problems[cue]['frequency cannot be derived from a denominator']+=1
            continue
        if cue in terms and normal(terms[cue])!=normal(cue):
            problems[cue]['term label disagrees with graph cue']+=1
        denoms[cue].add(N)
        target=normal(response)
        aggregates[cue][target]=aggregates[cue].get(target,0)+count
        witness.append((cue,target,count,N))
    totals={c:sum(v.values()) for c,v in aggregates.items()}
    scores={}
    for n in wanted:
        candidates=observed[n]
        if len(candidates)!=1:
            scores[n]=dict(valid=False,reason='缺精确物名' if not candidates else '多个原 cue 合并到同名',exposed=bool(candidates))
            continue
        c=next(iter(candidates))
        if problems[c] or len(denoms[c])!=1:
            scores[n]=dict(valid=False,reason='计数、标签或分母不能复算',issues=dict(problems[c]),exposed=True)
            continue
        N=next(iter(denoms[c]));amount=totals[c]
        if amount!=N:
            scores[n]=dict(valid=False,reason='源表应答合计与恢复分母不同',n=N,represented=amount,exposed=True)
            continue
        scores[n]=dict(valid=True,cue=c,counts=aggregates[c],n=N,exposed=True)
    return scores,len(rdf),witness


def coverage():
    verify()
    fit,test=old.question_maps()
    live=fit|test
    labels,token_ids=labels_and_tokens(list(live.values()))
    pairs=read(TRANSFER/'material.json')['pairs']
    subjects={a:dict(noun=q['noun'],family=q['family_id'],fit=(a,b) in fit,word=q['case_id'],
                color=live[a,'color']['case_id']) for (a,b),q in live.items() if b=='word'}
    tables,num,witness=read_graph({normal(s['noun']) for s in subjects.values()})
    results={}
    for key,subject in subjects.items():
        table=tables[normal(subject['noun'])]
        if not table['valid']:
            results[key]=subject|table
            continue
        pools={p:{label:sum(table['counts'].get(t,0) for t in variants) for label,variants in words.items()} for p,words in labels.items()}
        results[key]=subject|dict(valid=True,cue=table['cue'],n=table['n'],exposed=True,pools=pools,
                       pool_support={g:sum(v.values())>0 for g,v in pools.items()})
    checked=[(a,b) for a,b in pairs if results[a]['valid'] and results[b]['valid']]
    differs=[(a,b) for a,b in checked if results[a]['pools']['basic']!=results[b]['pools']['basic']]
    fit_count=sum(r['fit'] and r['valid'] for r in results.values())
    eval_count=sum(not r['fit'] and r['valid'] for r in results.values())
    c=dict(discovery=53,comparison=42,pairs=21,fit_count=fit_count,eval_count=eval_count,
           usable_pairs=len(checked),informative_pairs=len(differs),gate=fit_count>=28 and len(checked)>=12 and len(differs)>=8,
           graph_edges_checked=num,verified_singletons=sum(n==1 for _,_,n,_ in witness),shape={k:len(v) for k,v in token_ids.items()},
           required={'fit':28,'pairs':12,'informative':8},missing_reasons=dict(Counter(r['reason'] for r in results.values() if not r['valid'])),
           anchor_exposure='All comparison prompts historically observed through parent studies.',
           new_forwards=0,held_logits_read=False)
    save(D/'local-counts.json',results)
    save(D/'capacity.json',c)
    save(D/'material-lock.json',dict(sha=file_sha(D/'local-counts.json'),material=file_sha(D/'capacity.json'),
          confirmed_pairs=checked,informative=differs,token_ids=token_ids,utc=datetime.now(timezone.utc).isoformat()))
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),'EAT capacity on 95 items:',c,file=log,flush=True)
    print(c,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='coverage':
        coverage()
    elif sys.argv[1] in ('fit','evaluate'):
        from eat_association_score import fit_human, evaluate
        (fit_human if sys.argv[1]=='fit' else evaluate)()
