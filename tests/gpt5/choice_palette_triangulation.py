"""Freeze and compare full and restricted English colour distributions against German ratings."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import csv
import re
import shutil
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from german_english_colour_reference import (
    D as GERMAN, PALETTE, SECTIONS, BASIC, MODEL, WORDNET, WN_SHA, FROZEN,
    identity_key, colour, taxonomy, Client, checked_dir, file_sha, read,
    save, lines, write_lines, validate_plan, digest,
)
from keha_choice_source_history import D, METHOD, PAPER, REPO

ENTRY=Path(__file__).resolve()
TITLE='把英语选色限定到德语首批同选五色能解释多少分歧'
WHY='新增英国十一色逐回答复算。用同一批英国答卷的共同五色条件分布预测德国物名选色，测量固定选项范围的可解释差异。'
BOOK='Full_Item-Level_Data.xlsx'
CSV='dataexp1.csv'
SHEET='Trials RGB+colors Associations'
EXPECTED=('Color','Rate','HEX Format','R value','G value','B value','Color Wheel')
RULE=dict(
    scope='Keha et al. English name-cued 11-option task, no none, article N=298 and 143 names. Read only Color field from the public item-level table for votes. No identifying or participant-level rows enter archival artifacts. Compare the published word summary and author workbook first-order mode and agreement to recomputed counts. Keep discrepancies explicitly and score only rows confirmed for the source. Reusing German 3272, no new model, free-response or actual-object claims.',
    integrity='Freeze workbook hashes. The Trials RGB+colors Associations sheet has 143 blocks of eight columns, row 1 object and 1-based ID, row 2 schema headers, choice field at each block start from row 4. Verify the blocking, literal labels after grey/gray normalization, integer counts and rates. Check each empirical first mode versus CSV and workbook first-order summaries, timing not relevant. Published agreement scale is fractional or percent by whole-field format; match within 0.55 percentage points for both sources and store differences. Tied first modes remain in counts, abstain in the comparison. Missing publication labels or out-of-inventory trials are preserved for review and no unconfirmed row contributes.',
    identity='Read source identities and previously sealed German identity rows before any new English vote read. Use exact normalized whole English label using frozen 3272 aliases plus the singular/US examples grape, pea, chilli pepper, aluminium foil only. No component deletion, colour labels in identity join or new inferred translations. Borrow author-supplied translation even when polysemous, report exact single-WordNet-sense sensitivity. Score one representative per German family determined by stable hash and prioritize target panel before other and weak panels in pooled view; family assignments from 3272 remain immutable. Unmatched English and unmatched German raw metadata retained for base coverage, no reopened lockboxes.',
    rule='Full prediction argmax of all eleven empirical counts, unique. Restricted prediction argmax of counts conditional on membership in documented initial German five options red/yellow/green/blue/brown, unique and at least 20 actual retained choices plus at least 10% of original item votes. The restriction is computed from observed English 11-way responses, no hypothetical response substitution. German recorded none is its own category. German labels not among those five including white and combined raw labels excluded from the primary endpoint and retained as descriptive. The first German high red/green target sheet is primary by design. Other and weak/none sheets evaluated separately with the same score, but data collection may differ and interpretation is exploratory. Do not introduce this source into the 36 English free-response gate.',
    contrast='One family, one vote; paired gain d=1[English-five equals German]-1[English-eleven equals German]. Baselines are full eleven and leave-one-family-out German mode or same lexfile within-sheet shuffled English restricted mode. Uniform identity assignment is unrelated to matched colour by definition. Primary gate: mean gain at least 0.15, one-sided 95% family-bootstrap lower>0 and exact one-sided McNemar p<0.05, using 30,000 paired family draws seed3273. Freeze n>=24 and choose exact joint planning n from multinomial favourable .30, harmful .05 and unchanged .65, test power>=.80 for exact McNemar and mean; actual percentile lower additional. If too few, provide bounds, resolved and unresolved and all rescue/harm cases, no interchangeability or pure language/format causal claims.',
    storage='CPU only, no model forward. Save counts, source positions and hashes, no individual rows or workbook copied to the center. Readable local tokenization of exact public printed input words only.',
)


def planning():
    from scipy.stats import binom
    import numpy as np
    for n in range(24,201):
        probability=0.
        for discord in range(1,n+1):
            good=np.arange(discord+1)
            passes=(binom.sf(good-1,discord,.5)<.05)&((2*good-discord)/n>=.15)
            probability+=float(binom.pmf(discord,n,.35)*(binom.pmf(good,discord,.30/.35)[passes].sum()))
        if probability>=.80:
            return dict(n=n,power=probability,good=.30,bad=.05,unchanged=.65,scope='Planning two criteria; actual gate also imposes bootstrap lower bound.')
    raise RuntimeError('Required power unavailable')


def records_csv():
    with (D/CSV).open('r',encoding='utf-8-sig',newline='') as source:
        yield from csv.DictReader(source)


def freeze(token):
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'],flush=True)
    checked_dir(D,2**30,operation=TITLE)
    prior=read(D/'english-source-preview.json')
    assert prior['method']==METHOD and prior['search'][0]['total']==0
    assert all(file_sha(D/f)==d['sha256'] for f,d in prior['files'].items())
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    c=Client(token_file=token)
    check=c.request('/runs?'+urlencode(dict(method=METHOD,limit=100)))
    assert not check['total']
    old=prior['parents'][GERMAN.name]
    rec=c.request('/runs/'+old['run']+'/receipt?verify=true')
    assert rec['receipt_sha256']==old['receipt'] and rec['readback_verified'] and not rec['missing_core_roles']
    sha={a['name']:a['sha256'] for a in rec['artifacts']}
    extra=('identity-join.jsonl','questions.jsonl','freeze.json','protocol.json','case_results.jsonl')
    assert all(sha[n]==file_sha(GERMAN/n) for n in extra)
    save(D/'history.json',dict(search=check,source=file_sha(D/'english-source-preview.json'),
        german=dict(id=old['run'],receipt=old['receipt'],files={n:sha[n] for n in extra}),
        rationale=WHY))
    rows=[dict(case_id=f"uk-choice:{i:03}",name=r['word'].strip(),key=identity_key(r['word']),noun=r['word'].strip())
          for i,r in enumerate(records_csv(),1)]
    assert len(rows)==len({r['key'] for r in rows})==143
    write_lines(D/'questions.jsonl',rows)
    questions=file_sha(D/'questions.jsonl')
    save(D/'freeze.json',dict(rules=RULE,history=file_sha(D/'history.json'),questions=questions,
         palette=sorted(PALETTE),files={n:v['sha256'] for n,v in prior['files'].items()},
         wordnet=WN_SHA,tokenizer=read(FROZEN/'source.json')['tokenizer'],planning=planning()))
    base=read(GERMAN/'protocol.json')
    code=file_sha(ENTRY)
    plan=base|dict(title=TITLE,objective=WHY,principle='先锁定物义及家族，再从英国逐试数据重算同物十一色和条件五色，配对比较德国主色预测。',
       hypothesis='原选项范围的差异能在同物上解释英德的一部分选择题分歧。',
       alternatives='翻译、子类型、两群人的典型经验、问法、无特定色选项和同类先验。',
       criteria=RULE['contrast'],entrypoint_sha256=code,execution_args=['join','score'],
       dataset=base['dataset']|dict(id=METHOD,revision=questions,content_sha256=questions,questions_file_sha256=questions,
         split_manifest_sha256=digest([r['key'] for r in rows]),case_count=len(rows),exposure='Open author UK item labels only used to freeze alignments.'),
       acquisition=base['acquisition']|dict(model_id='Human forced-choice colour norms, CPU only',model_snapshot=digest([PAPER,prior['files'],old]),
         questions_file_sha256=questions,inputs_sha256=digest([questions,old['receipt']]),entrypoint_sha256=code,code_sha256=code,
         capture=dict(boundary='author aggregate and per-item vote counts',layers=['study tables'],readouts=['mode','label','count'])),
       analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=code,selection=dict(rules=RULE,freeze=file_sha(D/'freeze.json')),
         required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pf=c.preflight(plan)
    save(D/'preflight.json',pf)
    assert not any(set(x['reasons']) & {'same_acquisition_key','same_analysis_key'} for x in pf['matches'])
    run=c.start(pf,'palette-tri-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',run)
    shutil.copyfile(ENTRY,D/'test.py')
    print(run['id'],'required family pairs:',read(D/'freeze.json')['planning']['n'],flush=True)


def verify():
    plan=read(D/'protocol.json')
    assert digest(plan)==read(D/'preflight.json')['plan_sha256'] and file_sha(ENTRY)==plan['entrypoint_sha256']
    assert file_sha(D/'freeze.json')==plan['analysis']['selection']['freeze']
    assert read(D/'registration.json')['state']=='running'
    locked=read(D/'freeze.json')
    assert file_sha(D/'history.json')==locked['history'] and file_sha(D/'questions.jsonl')==locked['questions']
    assert file_sha(D/'english-source-preview.json')==read(D/'history.json')['source']
    assert all(file_sha(D/k)==sha for k,sha in locked['files'].items())
    assert all(file_sha(GERMAN/k)==sha for k,sha in read(D/'history.json')['german']['files'].items())
    assert file_sha(WORDNET/'wordnet.zip')==locked['wordnet']
    assert all(file_sha(MODEL/k)==sha for k,sha in locked['tokenizer'].items())
    return locked


def make_alignment():
    nouns,singular,attrs=taxonomy()
    group=defaultdict(list)
    for g in lines(GERMAN/'identity-join.jsonl'):
        if g['valid_label'] and g['category']:
            group[g['name']].append({k:g[k] for k in ('case_id','name','de','translation','category','family','sheet','lexical_senses')})
    result=[]
    for q in lines(D/'questions.jsonl'):
        keys=group[q['key']]
        ident=q['key'].replace(' ','_')
        sense=next((nouns[k] for k in [ident,*singular.get(ident,[])] if k in nouns),None)
        category=attrs.get(sense,(None,[]))[0]
        result.append(q|dict(category=category,matches=sorted(keys,key=lambda r:(SECTIONS.index(r['sheet']),digest([3273,r['case_id']])))))
    return result


def join():
    verify()
    alignment=make_alignment()
    write_lines(D/'identity-join.jsonl',alignment)
    save(D/'identity-seal.json',dict(sha=file_sha(D/'identity-join.jsonl'),source=file_sha(D/'freeze.json'),
         utc=datetime.now(timezone.utc).isoformat(),read_vote_values=False))
    print('Identity alignment frozen',len(alignment),'UK cases,',sum(bool(r['matches']) for r in alignment),'with overlap',flush=True)


def workbook_rows(z, sheet_index, strings):
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    root=ET.fromstring(z.read(f'xl/worksheets/sheet{sheet_index}.xml'))
    for row in root.findall('.//'+ns+'row'):
        values={}
        for cell in row.findall(ns+'c'):
            col=0
            for letter in re.sub(r'\d','',cell.get('r')):
                col=col*26+(ord(letter)-64)
            raw=cell.findtext(ns+'v')
            mode=cell.get('t')
            value=cell.findtext('.//'+ns+'t') if mode=='inlineStr' else strings[int(raw)] if raw is not None and mode=='s' else raw
            if value is not None:values[col-1]=value
        yield int(row.get('r')),values


def count_votes(path):
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(path) as z:
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        sheets={s.get('name'):i for i,s in enumerate(workbook.findall('.//'+ns+'sheet'),1)}
        strings=[''.join(t.text or '' for t in v.iter(ns+'t'))
                 for v in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        values=dict(workbook_rows(z,sheets[SHEET],strings))
        report=dict(workbook_rows(z,sheets['1st Order Colors Summary'],strings))
    header=values.pop(1)
    starts=list(range(0,143*8,8))
    packed={str(header[i]).strip().casefold():i for i in starts}
    assert len(packed)==143 and [int(header[i+1]) for i in starts]==list(range(1,144))
    second=values.pop(2)
    for start in starts:
        assert tuple(str(second.get(i)).strip() for i in range(start,start+7))==EXPECTED
    assert not values.pop(3,{})
    vote_counts={word:Counter() for word in packed}
    unrecognised={word:Counter() for word in packed}
    blanks=Counter()
    for row in values.values():
        for word,start in packed.items():
            value=row.get(start)
            if value is None or not str(value).strip():
                if row.get(start+1) is not None:blanks[word]+=1
                continue
            key=colour(str(value))
            if key not in BASIC:
                unrecognised[word][key]+=1
            else:
                vote_counts[word][key]+=1
    published={}
    report.pop(1)
    for row in report.values():
        if row.get(0) and row.get(1):
            word=row[0].strip().casefold()
            published[word]=(colour(row[1]),None if row.get(2) is None else float(row[2]))
    assert len(published)==143
    return vote_counts,unrecognised,blanks,published


def modes(counts,options):
    counts={k:counts[k] for k in options if counts.get(k,0)>0}
    if not counts:
        return []
    return sorted(k for k,v in counts.items() if v==max(counts.values()))


def percent(value):
    x=float(value)
    return x/100. if x>1 else x


def score():
    import numpy as np
    from scipy.stats import binomtest
    from transformers import AutoTokenizer
    frozen=verify()
    lock=read(D/'identity-seal.json')
    assert lock['sha']==file_sha(D/'identity-join.jsonl') and lock['source']==file_sha(D/'freeze.json') and not lock['read_vote_values']
    aligned=lines(D/'identity-join.jsonl')
    assert digest(aligned)==digest(make_alignment())
    votes,invalid,blanks,summary=count_votes(D/BOOK)
    printed={r['word'].strip().casefold():r for r in records_csv()}
    old={r['case_id']:r for r in lines(GERMAN/'case_results.jsonl')}
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rows=[]
    german=[]
    for r in aligned:
        name=r['name'].casefold()
        count=votes[name]
        n=sum(count.values())
        inner=sum(count[h] for h in PALETTE)
        full=modes(count,BASIC)
        sub=modes(count,PALETTE)
        row=printed[name]
        published_csv=colour(row['color'])
        workbook_mode,agreement=summary[name]
        empirical=max(count.values())/n if n else None
        csv_share=percent(row['agree'])
        workbook_share=percent(agreement) if agreement is not None else None
        delta=None if empirical is None else [(empirical-csv_share)*100.,
                None if workbook_share is None else (empirical-workbook_share)*100.]
        reconciled=bool(not invalid[name] and not blanks[name] and len(full)>0 and published_csv in full and
                         workbook_mode in full and delta is not None and all(x is not None and abs(x)<=.55 for x in delta))
        clear=bool(reconciled and len(full)==len(sub)==1 and inner>=20 and inner/n>=.10)
        valid_colour=dict(uk_counts={k:int(count.get(k,0)) for k in sorted(BASIC)}, total=n,common_votes=inner,
                          stored_full=published_csv, csv_agreement=csv_share,workbook_mode=workbook_mode,
                          workbook_agreement=workbook_share,delta_pp=delta,empirical_full_modes=full,conditional_modes=sub,
                          conditional_share={h:count.get(h,0)/inner for h in sorted(PALETTE)} if inner else {},
                          valid=reconciled,unknown_labels=dict(invalid[name]),blank_with_other_fields=blanks[name])
        joined=[]
        for bind in r['matches']:
            g=old[bind['case_id']]
            hue=g['german_color']
            result=None if not clear or hue not in PALETTE else int(sub[0]==hue)-int(full[0]==hue)
            entry=bind|dict(uk_id=r['case_id'],uk_name=r['name'],german_label=hue,german_raw=g['german_color_raw'],
                            german_agreement=g['agreement_pct'],german_strength=g['strength'],
                            actual_full=full[0] if len(full)==1 else None,subset_most=sub[0] if len(sub)==1 else None,
                            confirmed=clear,gain=result,source_owner='Tsaregorodtseva et al.')
            joined.append(entry)
            german.append(entry)
        rows.append(r|dict(uk=valid_colour,german=joined,token_ids=tk(r['name'],add_special_tokens=False).input_ids,
                           output=None, model_measured=False,
                           missing='无，本轮只重算公开人类选择题，无模型前向。'))
    matched_german=set(row['case_id'] for row in german)
    unjoined=[{k:r[k] for k in ('case_id','de','translation','name','sheet','family','valid_label')}
              for r in old.values() if r['case_id'] not in matched_german]

    def one_per_family(panel):
        families={}
        # Combine outcomes only after one family representative is selected from identities.
        for q in sorted(panel,key=lambda row:(SECTIONS.index(row['sheet']),digest([3273,row['uk_id'],row['case_id']]))):
            families.setdefault(q['family'],q)
        return list(families.values())

    def analyse(panel):
        reps=one_per_family(panel)
        valid=[r for r in reps if r['gain'] is not None]
        n=len(valid)
        d=np.array([r['gain'] for r in valid],dtype=float)
        good=int((d>0).sum());bad=int((d<0).sum())
        chosen=set(r['family'] for r in valid)
        affected=(good+bad)
        rng=np.random.default_rng(3273)
        draw=rng.integers(0,n,(30000,n)) if n else None
        ci=np.quantile(d[draw].mean(1),[.05,.95]).tolist() if n else [None,None]
        expected=0.
        p_null=None
        compared=0
        if n:
            baseline=0
            for r in valid:
                labels=Counter(y['german_label'] for y in valid if y['family']!=r['family'])
                if labels:
                    majority=sorted(labels,key=lambda h:(-labels[h],h))[0]
                    baseline+=int(r['german_label']==majority)
            strata=defaultdict(list)
            for r in valid:
                strata[(r['sheet'],r['category'])].append(r)
            for stratum in strata.values():
                if len(stratum)<2:continue
                compared+=len(stratum)
                expected+=sum(x['german_label']==y['subset_most'] for x in stratum for y in stratum if y!=x)/(len(stratum)-1)
            p_null=expected/compared if compared else None
        else:
            baseline=None
        required=frozen['planning']['n']
        improvement=float(d.mean()) if n else None
        p_exact=float(binomtest(good,affected,.5,alternative='greater').pvalue) if affected else 1.
        passed=bool(n>=required and improvement>=.15 and p_exact<.05 and ci[0]>0)
        return dict(identities=len(panel),family_upper=len(reps),n=n,proved=n>=required,
                    full_correct=sum(r['actual_full']==r['german_label'] for r in valid),
                    common_correct=sum(r['subset_most']==r['german_label'] for r in valid), good=good,bad=bad,
                    mean=improvement,ci90_one_sided=[ci[0],ci[1]],p=p_exact,passed=passed,
                    fixed_german_leave_family_correct=baseline,same_layer_category_wrong_baseline=p_null,
                    matching_control_families=compared,
                    selected=[r['case_id'] for r in reps],scored=[r['case_id'] for r in valid],
                    excluded=[dict(case=r['case_id'],label=r['german_label'],confirmed=r['confirmed']) for r in reps if r['family'] not in chosen])
    panels={s:analyse([q for q in german if q['sheet']==s]) for s in SECTIONS}
    con=dict(uk_rows=len(rows),uk_votes=sum(r['uk']['total'] for r in rows),
             confirmed=sum(r['uk']['valid'] for r in rows),unconfirmed=[r['name'] for r in rows if not r['uk']['valid']],
             comparable_uk=sum(bool(r['german']) for r in rows),german_linked=len(matched_german),
             german_unlinked=len(unjoined),german_outside_palette=[r for r in german if r['german_label'] not in PALETTE],
             strict_single_sense=analyse([r for r in german if r['sheet']==SECTIONS[0] and r['lexical_senses']==1]),
             panels=panels,primary=panels[SECTIONS[0]],all=analyse(german),planning=frozen['planning'],model_forwards=0)
    save(D/'conclusion.json',con)
    write_lines(D/'case_results.jsonl',rows)
    write_lines(D/'unjoined-german.jsonl',unjoined)
    save(D/'validation.json',dict(identity_lock=lock['sha'],sources=dict(english_book=frozen['files'][BOOK],
          german_receipt=read(D/'history.json')['german']['receipt']),n=143,total_votes=con['uk_votes'],
          agreement_reconciled=con['confirmed'],participant_rows_archived=0))
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),'143/143 UK objects,',con['uk_votes'],'deidentified colour votes',
              'primary family gate',con['primary']['n'],'/',frozen['planning']['n'],file=log,flush=True)
    print({k:v for k,v in con.items() if k not in ('all','panels','german_outside_palette','strict_single_sense')},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='join':
        join()
    elif sys.argv[1]=='score':
        score()
