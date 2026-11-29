"""Freeze an identity-based join before comparing the German and English human ratings."""
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from urllib.parse import urlencode
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import shutil
import re
import unicodedata

from frozen_request_capacity import (
    REF, WORDNET, WN_SHA, D as FROZEN, MODEL,
    Client, checked_dir, file_sha, read, save, lines, write_lines, validate_plan,
    digest, taxonomy, candidate_tokens,
)
from published_name_colour_capacity import D as PERRY

D = REF.parent/'german_english_colour_reference_v1'
ENTRY = Path(__file__).resolve()
TITLE = '德语限项选色与英语自由答色能否在同一物义上共用参照'
WHY = '新增两种人类测量方法在同一物义上的直接对齐，量化候选色范围和译名的影响。独立于旧 Qwen 跨语言预测与物对容量。'
METHOD = 'human-colour-reference-german-choice-versus-english-name.v1'
SOURCE = 'https://osf.io/download/qepcu/'
PAPER = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10960311/'
HASH = '5f8297d61816f55b108ee9b164e6ad0741e74e280770db0dfbae95177d0e8ada'
XLSX = D/'Ratings_items_fillers.xlsx'
BASIC = set('black white gray red green yellow blue brown purple pink orange'.split())
PALETTE = set('red yellow green brown blue'.split())
SECTIONS = ['Target_items_gereen_red','Fillers_exp_4&7','Fillers_exp_6&8']
ALIASES = {'aluminum foil':'aluminium foil','bell peppers':'bell pepper','chili pepper':'chilli pepper',
           'chili peppers':'chilli pepper','grapes':'grape','peas':'pea','snow man':'snowman'}
INPUT = {REF: ('materials.jsonl','questions.jsonl','protocol.json'),
         PERRY: ('questions.jsonl','case_results.jsonl','supplement-review.json'),
         FROZEN: ('families.json','case_results.jsonl','freeze.json','protocol.json')}
RULE = dict(
    materials='All three documented public selected German sheets, 60 printed rows each. Attach source edition, sheet and row number. They need not be mutually exclusive or the full pretest. Target sheet selected high red and green. Other-colour fillers and low/no-colour fillers have different selection. The latter pool includes a second German pretest of 10 people in addition to the first one of 16; do not infer a per-item denominator from the rounded values.',
    identity='Stage 1 only reads German word and author English translation and English printed labels and study/scope membership. NFKC and exact full lexical alias list. No machine translation. Reject English alternatives that point to different meanings, obscured or partial word matches, part/state descriptors present only on one side and compounds that do not map to an existing English full label. Generic exact label plus lexical sense support is the broad alignment. Strict sensitivity requires a single WordNet noun synset; record wider ambiguity and no-noun tags. All known parent and first-synset connections define independent families; each pooled and per-sheet estimate gets one row per family. Priority: author sheet target, other-colour, diffuse (pooled), then stable deterministic hash of case ID. This selection ignores colour.',
    english='Primary source only name-cued English free reports from sighted Kim and Perry/Saffran Table 2. Source order Kim experiment 3, Perry, Kim experiment 1, ordered before outcomes. Keep both studies independently visible. Kim term frequencies and Perry agreement for printed typical colour are distinct. Preserve a low report share, set an unresolved primary mode when named typical colour has <=50% or two colours or current archived Kim lacks a unique answer. CoDa, documented Memory Colors, Tanaka separately as English auxiliary where protocol differs or is not confirmed for the strict free definition. Nagai Japanese remains outside English panels. Never use photo colours.',
    endpoint='German reported selected basic label versus English lexical basic mode. Grey -> gray; German strings remain verbatim. German none explicitly means the offered no-particular-colour response; it is not the basic colour white. Keep all nonbasic, absent, off-palette English, and source conflict. Main comparison counts an available resolved English basic reference paired with German none as disagreement; no reclassification as absence. Report all possible discordance sources and sensitivity restricted to original five common colour options. Do not assign a causal share to language versus answer format (different participants and selected items).',
    analysis='Estimate per-sheet and pooled raw agreement on one representative per independent family. Null binomial p<=.65, one-sided alpha .05; plan at .85 true and at least .80 power, find exact minimum n by binomial survival, keeping >=24. Additionally require at least .15 above mean 30,000 within-author-sheet English-label permutations, one-sided p<.05 and positive excess. State family-level exact one-sided interval and source mixing. If underpowered show observed counts, counterexamples and possible upper capacity, no equivalence conclusion. CoDa and other sources are descriptive and separate. Check all stored values against workbook fields. No GPU acquisition.',
)


def worksheets(path, identities_only=False):
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(path) as z:
        ss = ET.fromstring(z.read('xl/sharedStrings.xml'))
        strings = [''.join(t.text or '' for t in row.iter(ns+'t')) for row in ss]
        indexes=ET.fromstring(z.read('xl/workbook.xml')).findall('.//'+ns+'sheet')
        for i,sheet in enumerate(indexes,1):
            tag = sheet.get('name')
            assert tag in SECTIONS
            s=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            identity_columns={'A','B','E'} if tag==SECTIONS[0] else {'A','B','C'}
            for row in s.findall('.//'+ns+'row'):
                if row.get('r')=='1':
                    continue
                cells={}
                for c in row.findall(ns+'c'):
                    a=re.sub(r'\d','',c.get('r'))
                    if identities_only and a not in identity_columns:
                        continue
                    v=c.findtext(ns+'v')
                    if v is not None:
                        cells[a]=strings[int(v)] if c.get('t')=='s' else v
                if 'A' not in cells:
                    continue
                case=dict(case_id=f"de-colour:{i}:{row.get('r')}",row=int(row.get('r')),sheet=tag,
                          source_item=int(cells['A']),de=cells['B'],translation=cells['E' if tag==SECTIONS[0] else 'C'])
                if not identities_only:
                    case.update(de_raw=cells['F'],de_share_raw=cells.get('C' if tag==SECTIONS[0] else 'D'),
                                 de_strength_raw=cells.get('D' if tag==SECTIONS[0] else 'E'))
                yield case


def norm(value):
    value=unicodedata.normalize('NFKC',value).lower().strip()
    return ' '.join(re.findall('[a-z]+',value.replace('’',"'")))


def identity_key(value):
    name=norm(value)
    return ALIASES.get(name,name)


def colour(value):
    text=(value or '').strip().lower()
    return 'gray' if text=='grey' else text


def plan_power():
    from scipy.stats import binom
    for n in range(24,201):
        critical = next((x for x in range(n+1) if binom.sf(x-1,n,.65)<=.05),None)
        if critical is not None:
            power = float(binom.sf(critical-1,n,.85))
            if power>=.80:
                return dict(n=n,critical=critical,power=power,h0=.65,reference=.85,alpha=.05)
    raise ValueError('No sufficient planning size within the declared grid')


def freeze(token):
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'],flush=True)
    checked_dir(D,2**30,operation=TITLE)
    assert file_sha(XLSX)==HASH and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    client=Client(token_file=token)
    search=[]
    for field,key in [('method',METHOD),('q','10.17605/OSF.IO/N7M9U'),('q','德语 限项选色'),('q','典型色跨语言'),('q','人类参照可比性')]:
        res=client.request('/runs?'+urlencode({field:key,'limit':100}))
        search.append(dict(field=field,key=key,total=res['total'],hits=[(r['id'],r['plan']['title']) for r in res['items']]))
    assert search[0]['total']==0
    parents={}
    for directory,names in INPUT.items():
        ack=read(directory/'closeout.json')
        rec=client.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert rec['readback_verified'] and not rec['missing_core_roles'] and ack['receipt']==rec['receipt_sha256']
        sources={a['name']:a['sha256'] for a in rec['artifacts']}
        assert all(file_sha(directory/n)==sources[n] for n in names)
        parents[directory.name]=dict(run=ack['run'],receipt=ack['receipt'],inputs={n:sources[n] for n in names})
    save(D/'history.json',dict(queries=search,parents=parents,increment=WHY))
    names=list(worksheets(XLSX,identities_only=True))
    assert Counter(q['sheet'] for q in names)==dict.fromkeys(SECTIONS,60)
    for q in names:
        q['name']=identity_key(q['translation'])
        q['noun']=q['name']
    write_lines(D/'questions.jsonl',names)
    qs=file_sha(D/'questions.jsonl')
    tokenizers=read(FROZEN/'source.json')['tokenizer']
    freeze_data=dict(rules=RULE,aliases=ALIASES,sheets=SECTIONS,source=dict(paper=PAPER,url=SOURCE,sha256=HASH),
          history=file_sha(D/'history.json'),questions=qs,wordnet=WN_SHA,tokenizer=tokenizers,power=plan_power())
    save(D/'freeze.json',freeze_data)
    base=read(REF/'protocol.json')
    code=file_sha(ENTRY)
    plan=base|dict(title=TITLE,objective=WHY,principle=RULE,
        hypothesis='德语限项选色与英语自由答色在身份一致时稳定同向，并超过按题目层选择的颜色先验。',
        alternatives='色域限制造成替代、低一致无单色、译名或部位失配、对象家族重复、语种与答题格式混杂。',
        criteria=str(RULE['analysis']),entrypoint_sha256=code,execution_args=['join','score'],
        dataset=base['dataset']|dict(id=METHOD,revision=qs,content_sha256=qs,questions_file_sha256=qs,
                  split_manifest_sha256=digest([q['case_id'] for q in names]),case_count=len(names),
                  exposure='Open independent human ratings. Identity alignment fixed before cross-source outcome comparison.'),
        acquisition=base['acquisition']|dict(model_id='Public German and English human colour reports (CPU)',
                 model_snapshot=digest([SOURCE,HASH,parents]),questions_file_sha256=qs,
                 inputs_sha256=digest([qs,HASH]),entrypoint_sha256=code,code_sha256=code,
                 capture=dict(boundary='human measures only',layers=['source tables'],readouts=['relative label','agreement','strength'])),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=code,
            selection=dict(rules=RULE,freeze=file_sha(D/'freeze.json')),required_artifact_roles=['questions','case_results','results','evidence']))
    plan['principle']='先按两边名义物义和题型冻结逐行对应，再比较德国选择题和英语无图自由答色的基本色。'
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pre=client.preflight(plan)
    save(D/'preflight.json',pre)
    assert not any('same_analysis_key' in r['reasons'] or 'same_acquisition_key' in r['reasons'] for r in pre['matches'])
    reg=client.start(pre,'de-en-colour-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',reg)
    shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'], 'required independent families',freeze_data['power']['n'],flush=True)


def verify():
    plan=read(D/'protocol.json')
    assert plan['entrypoint_sha256']==file_sha(ENTRY) and digest(plan)==read(D/'preflight.json')['plan_sha256']
    assert file_sha(D/'freeze.json')==plan['analysis']['selection']['freeze']
    frozen=read(D/'freeze.json')
    assert read(D/'registration.json')['state']=='running'
    assert file_sha(D/'history.json')==frozen['history'] and file_sha(D/'questions.jsonl')==frozen['questions']
    assert file_sha(XLSX)==frozen['source']['sha256'] and file_sha(WORDNET/'wordnet.zip')==frozen['wordnet']
    assert all(file_sha(D.parent/f/n)==h for f,p in read(D/'history.json')['parents'].items() for n,h in p['inputs'].items())
    return frozen


def blind_join():
    import networkx as nx

    frozen=verify()
    cases=lines(D/'questions.jsonl')
    archived=lines(REF/'materials.jsonl')
    perry=lines(PERRY/'questions.jsonl')
    previous=lines(FROZEN/'case_results.jsonl')
    role=defaultdict(list)
    for row in archived:
        for j,h in enumerate(row['human']):
            if h['source']=='Kim' and h['raw']['group']!='S':
                continue
            role[identity_key(row['name'])].append(dict(source=h['source'],case=row['name'],index=j,
                                                       source_id=h['id'],generic=h['scope']=='generic'))
    for r in perry:
        role[identity_key(r['name'])].append(dict(source='Perry',case=r['case_id'],index=0,source_id='Table 2',generic=True))
    tax,singular,attributes=taxonomy()
    wn_senses={}
    with ZipFile(WORDNET/'wordnet.zip') as z:
        for item in z.read('wordnet/index.noun').decode('ascii').splitlines():
            if item and not item.startswith(' '):
                parts=item.split()
                wn_senses[parts[0]]=int(parts[2])
    owners={}
    graph=nx.Graph()
    def add(ident,keys):
        graph.add_node(ident)
        for key in keys:
            graph.add_edge(ident,owners.setdefault(key,ident))
    for row in previous:
        add(('archived',row['case_id']),[*map(tuple,row['keys']),('family',row['family'])])
    new=[]
    for row in cases:
        n=row['name']
        lemma=n.replace(' ','_')
        variants=[lemma,*singular.get(lemma,[])]
        sense=next((tax[l] for l in variants if l in tax),None)
        sense_count=next((wn_senses[l] for l in variants if l in wn_senses),0)
        category,parents=attributes.get(sense,(None,[]))
        raw=row['translation']
        name_parts=n.split()
        valid_label=bool(name_parts) and not re.search(r'[/();,]|\bor\b',raw.lower())
        keys=[('de',row['de'].strip().casefold()),('identity',n)]+[('parent',p) for p in parents]
        if name_parts:
            head=name_parts[-1]
            keys.extend(('tail',w) for w in [head,*singular.get(head,[])])
        if sense: keys.append(('sense',sense))
        add(('new',row['case_id']),keys)
        candidates=role[n] if valid_label else []
        # Admission uses only known task variants and generic scope, without reading colour agreement.
        free=[p for p in candidates if p['generic'] and p['source'] in ('Kim','Perry')]
        ordering=lambda v:(0 if v['source']=='Kim' and v['source_id'].startswith('3/') else
                           1 if v['source']=='Perry' else 2, v['case'],v['index'])
        free.sort(key=ordering)
        new.append(row|dict(category=category,first_sense=sense,lexical_senses=sense_count,valid_label=valid_label,
                            english_identity_candidates=candidates,free_selected=free[0] if free and sense else None))
    group={}
    components=list(nx.connected_components(graph))
    for component in components:
        ids=sorted(v for k,v in component if k=='new')
        if ids:
            family=digest([3272,sorted(component)])[:18]
            group.update({k:family for k in ids})
    for row in new:
        row['family']=group[row['case_id']]
    return new


def join():
    rows=blind_join()
    write_lines(D/'identity-join.jsonl',rows)
    save(D/'identity-seal.json',dict(rows=len(rows),sha=file_sha(D/'identity-join.jsonl'),
          timestamp=datetime.now(timezone.utc).isoformat(),policy=file_sha(D/'freeze.json'),
          source_colour_decoded=False, candidates=sum(r['free_selected'] is not None for r in rows)))
    print('Identity joins frozen:',len(rows),'rows; English free exact-label matches',sum(r['free_selected'] is not None for r in rows),flush=True)


def score():
    import numpy as np
    from scipy.stats import beta
    from transformers import AutoTokenizer
    frozen=verify()
    seal=read(D/'identity-seal.json')
    assert seal['sha']==file_sha(D/'identity-join.jsonl') and seal['source_colour_decoded'] is False
    joined=lines(D/'identity-join.jsonl')
    assert digest(joined)==digest(blind_join())
    source={r['case_id']:r for r in worksheets(XLSX)}
    norms={r['name']:r['human'] for r in lines(REF/'materials.jsonl')}
    perry={r['case_id']:r for r in lines(PERRY/'questions.jsonl')}
    rows=[]
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    for r in joined:
        case=r['case_id']
        d=source[case]
        de=colour(d['de_raw'])
        no_colour=de=='none'
        primary=r['free_selected']
        english=[]
        for h in r['english_identity_candidates']:
            if h['source']=='Perry':
                p=perry[h['case']]
                label=p['hue'] if p['reported_pct']>50 else None
                raw=dict(author_label=p['reference'],pct=p['reported_pct'],panel=p['participant_panel'])
            else:
                p=norms[h['case']][h['index']]
                assert h['source']==p['source'] and h['source_id']==p['id']
                label=colour(p['colour'])
                raw=p['raw']
            english.append(dict(reference=h,basic=label if label in BASIC else None,raw=raw))
        ref=next((s for s in english if s['reference']==primary),None)
        en=ref['basic'] if ref else None
        status=('译名或通指身份待核' if not r['valid_label'] or not r['category'] else
                '缺英语自由答色参照' if not primary else '英语参照主色未确定' if en is None else
                '德语选择无固定颜色' if no_colour else '英语常见色不在德语预试五色' if en not in PALETTE else
                '两边基本色一致' if en==de else '两边基本色不同')
        values=[float(d[s]) if d[s] is not None else None for s in ('de_share_raw','de_strength_raw')]
        share,strength=values
        assert share is None or 0<=share<=100
        assert strength is None or 1<=strength<=7
        proposals={}
        if r['name'] and r['valid_label'] and len(r['name'].split())<=6:
            proposals,_,_=candidate_tokens(tokenizer,r['name'])
        rows.append(r|dict(german_color_raw=d['de_raw'],german_color=de,agreement_pct=share,strength=strength,
            english=english,free=ref,english_basic=en,scope_result=status,source_input_tokens=proposals,output=None,
            model_measured=False,missing='无，本轮只比较人类参照并核对分词，未运行模型。'))

    def representative(cases):
        picked={}
        for r in sorted(cases,key=lambda r:(SECTIONS.index(r['sheet']),digest([3272,r['case_id']]))):
            picked.setdefault(r['family'],r)
        return list(picked.values())

    def stat(cases, english_field):
        n=len(cases)
        h=sum(r[english_field]==r['german_color'] for r in cases)
        lower=float(beta.ppf(.05,h,n-h+1)) if h else 0.
        return dict(n=n,equal=h,hue_agreement=h/n if n else None,lower=lower)

    def chance(cases):
        if not cases:
            return dict(mean=None,p=None,improvement=None)
        rng=np.random.default_rng(3272)
        null=np.zeros(30000,dtype=int)
        observed=sum(r['english_basic']==r['german_color'] for r in cases)
        expected=0.
        for section in SECTIONS:
            subset=[r for r in cases if r['sheet']==section]
            if not subset:continue
            a=np.array([r['english_basic'] for r in subset])
            b=np.array([r['german_color'] for r in subset])
            perm=rng.permuted(np.tile(a,(30000,1)),axis=1)
            null+=(perm==b).sum(axis=1)
            expected+=float((a[:,None]==b).sum()/len(subset))
        assert abs(expected-null.mean())<.065*len(cases)
        return dict(mean=expected/len(cases),p=float((1+(null>=observed).sum())/(1+len(null))),
                    improvement=(observed-expected)/len(cases))

    def summaries(cases):
        identities=[r for r in cases if r['free_selected']]
        chosen=representative(identities)
        scored=[r for r in chosen if r['english_basic'] is not None]
        strict=[r for r in scored if r['lexical_senses']==1]
        within=[r for r in scored if r['english_basic'] in PALETTE]
        counts=dict(identities=len(identities),family_upper=len(chosen),observed=stat(scored,'english_basic'),
                    slots_in_common_palette=stat(within,'english_basic'),strict_single_sense=stat(strict,'english_basic'),
                    selected=[r['case_id'] for r in chosen],resolved=[r['case_id'] for r in scored],chance=chance(scored),
                    outside_german_palette=[r['case_id'] for r in scored if r['english_basic'] not in PALETTE],
                    none=[r['case_id'] for r in scored if r['german_color']=='none'],
                    discordant=[r['case_id'] for r in scored if r['german_color']!=r['english_basic']])
        return counts

    all_summary=summaries(rows)
    by={s:summaries([r for r in rows if r['sheet']==s]) for s in SECTIONS}
    descriptive={}
    for panel in ('CoDa','memory','tanaka'):
        offered=[]
        for r in rows:
            if not r['valid_label'] or not r['category']:continue
            options=[s['basic'] for s in r['english'] if s['reference']['source']==panel and
                      s['reference']['generic'] and s['basic'] is not None]
            if len(set(options))==1:
                offered.append(r|dict(auxiliary=options[0]))
        descriptive[panel]=stat(representative(offered),'auxiliary')
    observed=all_summary['observed']
    null=all_summary['chance']
    pass_gate=bool(observed['n']>=frozen['power']['n'] and observed['lower']>.65 and null['p']<.05 and null['improvement']>=.15)
    counts=dict(total_rows=len(rows),native_german_distinct=len(set(r['de'].casefold().strip() for r in rows)),
                literal_translations=len({r['name'] for r in rows}),sheets=by,primary=all_summary,auxiliary=descriptive,
                new_forwards=0,material_gate=observed['n']>=frozen['power']['n'],passed=pass_gate,plan=frozen['power'],
                source_color_counts=dict(Counter(r['german_color'] for r in rows)))
    write_lines(D/'case_results.jsonl',rows)
    save(D/'conclusion.json',counts)
    save(D/'validation.json',dict(identities_blind_key=seal['sha'],frozen_verified=file_sha(D/'freeze.json'),
          independent_reconstruction=True,source_rows=len(source),questions=len(rows),plan=frozen['power'],
          native_values=0,tested_fields=['label','agreement','strength','case ID and original row']))
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),len(rows),'/',len(rows),'human-only rows',
              'resolved family pairs:',observed,'minimum',frozen['power']['n'],file=log,flush=True)
    print({k:v for k,v in counts.items() if k not in ('primary','sheets')} | {'primary':all_summary},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='join':
        join()
    elif sys.argv[1]=='score':
        score()
