"""Pre-register linkage from published discrete associations to archived Qwen colour prompts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile
import csv
import io
import re
import shutil
import sys

from full_request_mixture_material import D as MIXTURE, TRAIN, TRANSFER, Client, checked_dir, read, save, file_sha, lines
from full_request_shift import MODEL, digest, validate_plan, write_lines
from neutral_lexicon_transfer_material import D as WORDS

ENTRY=Path(__file__).resolve()
D=MIXTURE.parent/'human_free_association_colour_v1'
METHOD='human-discrete-free-association-colour-prior.v1'
TITLE='人类第一联想能否额外预测模型的无档案物名答色'
WHY='在历史 53/42 物名上加入独立人类词汇联想分布，和共同问色先验、冻结模型自身预测、同类错名作对照。明确联合覆盖、单例缺失和统计增益。'
USF='https://digitalcommons.usf.edu/psy_facpub/2437/'
PUBLISHED='https://link.springer.com/article/10.3758/BF03195588'
ZIPURL='https://static-content.springer.com/esm/art%3A10.3758%2FBF03195588/MediaObjects/Nelson-BRM-2004.zip'
ZIP=D/'Nelson-BRM-2004.zip'
SHA='8c31ee14e609c3234383aa8ce1c4ae7bfa63d04f22f10f201022256cabaa5175'
SWOW='https://smallworldofwords.org/en/project/research'
RULE=dict(
  source='Use author-published USF Appendix A1/A2 first written associate counts. SWOW-EN18 official release requires a name and email and no user permission to send them. Use legal no-form USF alternate and cite both paper and publisher archive. Distributed center keeps derived study results only, no human data tables. USF omits responses given by only one person. A missing cue is missing, not zero; an unprinted tested response has lower 0 and upper 1 count, not a measured zero. Primary uses lower counts, sensitivity adds one per unprinted response. Preserve denominator and exact alias decisions locally.',
  inclusion='Fixed 53 original discovery and 42 originally exposed comparison nouns in 21 frozen same-lexfile, same-boundary pairs. Join direct English standardized spelling only: lowercase, spaces for hyphens, whitespace collapse and literal approved US/UK aluminum/aluminium, gray/grey colour spelling. No stem approximations or dropping noun qualifiers. Pair must carry valid cues for both. Retain documented homographs and run exclusion sensitivity; do not assume fixed sense. If no lower-count hue evidence for two objects, the paired gain is still counted. Do not open unseen families or acquire new forwards.',
  features='Main panel: next-token conditional probabilities inside the 11 basic colours. Only verify one-token exact boundary appends for lower case and title case, combine both only if all 11 colour groups (gray and grey both) pass all bound prefixes. Secondary use the frozen four 13-word panels from 3267, lowercase single token only with exact boundary check; same sizing and selection. Record all independent original complete strings and first tokens without treating panel predictions as full sequence forecasts.',
  forecast='For cue x, word-pool j and USF counted response k, let u_xk=(c_xk+8g_k)/(sum_j c_xj+8), where g is pooled training USF counts +0.5 per class, normalized. h_xk=log(u_xk/g_k). For discovery each own model baseline must be rebuilt leave-one-family-out using the original fixed lambda, arithmetic average colour distribution and mean colour-minus-word centered logit shift from the other 52; held cases use saved 3269 forecasts. Shared colour prior C is trained only on original 53, LOO for discovery. Conditional base is probability on the vocabulary subset normalized within subset. Fit one nonnegative scalar beta∈[0,2] per panel/base on USF-present discovery families by mean KL to model true colour conditional distribution. Held human adjustment multiplies each baseline by exp(beta h), then renormalizes. Same held beta, matched wrong human noun as sham. No Qwen generation or target identities used as attributes.',
  primary='Primary contrasts in basic-colour conditional KL, positive means better: shared C vs C+human, frozen own Qwen mixture vs own Qwen mixture+human, same Qwen baseline with wrong-cue adjustment vs correct-cue adjustment. Require ≥28 usable discovery families and ≥12 complete historical cue pairs, of which ≥8 contain different positive primary USF counts across the two names. Each contrast mean ≥0.05 nat and Bonferroni simultaneous 95% bootstrap lower >0; resample disjoint word pairs (30,000 seed 3274). Reuse of historically observed targets limits this to retrospective comparison. Report full baseline/native/sensitivity outcomes, not an explanation of real object memory. If inadmissible, do not open or rescore held Qwen vocabularies and record data coverage and why.',
  secondary='Fine and three plain-word matched controls: compute the same discovery-only coefficients and compare own model predictive gain across matched groups descriptively if primary data gate passes. Fit and report a word-request shared baseline on held source words separately as a diagnostic for general associations. Confounds include sparse responses, actual English lexical identity/polysemy, response forms, censored singleton observations, model request instruction, reference versus prediction.',
)


def normal(name):
    s=' '.join(re.split(r'[-\s]+',name.strip().lower()))
    return {'aluminium':'aluminum','aluminium foil':'aluminum foil'}.get(s,s)


def question_maps():
    qtrain=lines(TRAIN/'questions.jsonl')
    qtest=lines(TRANSFER/'questions.jsonl')
    fit={(q['id'],q['condition']):q for q in qtrain if q['condition'] in ('word','color')}
    test={(q['id'],q['arm']):q for q in qtest if not q['anchor']}
    assert len(fit)==106 and len(test)==84
    assert not set(fit)&set(test)
    return fit,test


def freeze(token):
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'],flush=True)
    checked_dir(D,2*2**30,operation=TITLE)
    assert file_sha(ZIP)==SHA
    c=Client(token_file=token)
    search=[]
    for field,term in [('method',METHOD),('q','10.3758/BF03195588'),('q','SWOW'),('q','USF 自由联想'),('q','第一联想词 人类')]:
        j=c.request('/runs?'+urlencode({field:term,'limit':100}))
        search.append(dict(field=field,term=term,total=j['total'],ids=[r['id'] for r in j['items']]))
    assert not search[0]['total']
    parents={}
    verified_files={
        TRAIN:['questions.jsonl','vocab.json','native-answers.jsonl','transfer-lexicons.json'],
        TRANSFER:['questions.jsonl','material.json','protocol.json','fit.npz','word/vocab.json','color/vocab.json',
                  'word/native-answers.jsonl','color/native-answers.jsonl','case_results.jsonl'],
        MIXTURE:['forecast.npz','forecast-seal.json','weight.json','case_results.jsonl','protocol.json'],
        WORDS:['lexicons.json','protocol.json'],
    }
    verified_files[TRAIN].extend(read(TRAIN/'vocab.json')['files'])
    for arm in ('word','color'):
        verified_files[TRANSFER].extend(arm+'/'+n for n in read(TRANSFER/arm/'vocab.json')['files'])
    for directory,files in verified_files.items():
        ack=read(directory/'closeout.json')
        r=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and ack['receipt']==r['receipt_sha256']
        hs={x['name']:x['sha256'] for x in r['artifacts']}
        for n in files:assert hs[n]==file_sha(directory/n),(directory.name,n)
        parents[directory.name]=dict(run=ack['run'],receipt=ack['receipt'],files={n:hs[n] for n in files})
    with ZipFile(ZIP) as z:
        terms=z.read('Nelson-BRM-2004/ReadMe_Terms_of_Use.txt').decode('cp1252').replace('\r','')
        assert 'non-commercial' in terms and 'stipulation' in terms
    save(D/'history.json',dict(queries=search,parents=parents,increment=WHY,
         unavailable_swow=dict(source=SWOW,access='Official download requests name and email. No identity submitted.'),
         source=dict(paper=PUBLISHED,archive=ZIPURL,sha=SHA,terms='Research non-commercial usage, cite paper and publisher archive.')))
    shutil.copyfile(TRANSFER/'questions.jsonl',D/'questions.jsonl')
    seal=dict(rules=RULE,history=file_sha(D/'history.json'),source=SHA,questions=file_sha(D/'questions.jsonl'),
              tokenizer=file_sha(MODEL/'tokenizer.json'))
    save(D/'freeze.json',seal)
    base=read(TRANSFER/'protocol.json')
    code=file_sha(ENTRY)
    plan=base|dict(title=TITLE,objective=WHY,
        principle='在冻结词表和开放历史物名上，以人类第一联想相对频率修正模型先验，在另批旧家族比较增量。',
        hypothesis='独立人类联想在共同问色先验和原生模型条件预测之外还有可重复词级信号。',
        alternatives='局部词汇背景、少数高频颜色、调查单例节略、词义歧义、家族重合和输出条件归一化。',
        criteria=RULE['primary'],entrypoint_sha256=code,execution_args=['coverage','fit-only-if-gate-passes'],
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=code,
                      selection=dict(rules=RULE,freeze=file_sha(D/'freeze.json')),
                      required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pf=c.preflight(plan)
    save(D/'preflight.json',pf)
    parent=parents[TRANSFER.name]['run']
    assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'human-assoc-'+digest(plan)[:18],'analysis_only',WHY,parent)
    save(D/'registration.json',reg)
    shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],flush=True)


def verify():
    p=read(D/'protocol.json')
    assert read(D/'registration.json')['state']=='running'
    assert digest(p)==read(D/'preflight.json')['plan_sha256'] and file_sha(ENTRY)==p['entrypoint_sha256']
    assert file_sha(D/'freeze.json')==p['analysis']['selection']['freeze']
    f=read(D/'freeze.json')
    assert file_sha(D/'history.json')==f['history'] and file_sha(D/'questions.jsonl')==f['questions']
    assert file_sha(ZIP)==f['source'] and file_sha(MODEL/'tokenizer.json')==f['tokenizer']
    for folder,r in read(D/'history.json')['parents'].items():
        assert all(file_sha(D.parent/folder/n)==h for n,h in r['files'].items())
    return f


def forward_rows(z, name):
    with z.open(f'Nelson-BRM-2004/Appendices .csv files/{name}.csv') as inp:
        reader=csv.DictReader(io.TextIOWrapper(inp,encoding='cp1252',newline=''))
        assert 'Cues' in reader.fieldnames and 'Forward Strength' in reader.fieldnames
        for row in reader:
            yield row


def coverage():
    from tokenizers import Tokenizer

    verify()
    fit,test=question_maps()
    pairs=read(TRANSFER/'material.json')['pairs']
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    lex=read(WORDS/'lexicons.json')
    core=['black','blue','brown','gray','green','orange','pink','purple','red','white','yellow']
    labels={'basic':{w:[w,'grey'] if w=='gray' else [w] for w in core}}
    labels.update({pool:{w:[w] for w in group} for pool,group in lex['groups'].items()})
    candidates={p:{w:sorted(set(x for s in words for x in ([s,s.title()] if p=='basic' else [s])))
                   for w,words in groups.items()} for p,groups in labels.items()}
    live={**fit,**test}
    token_ids={}
    for group,v in candidates.items():
        positions={}
        for label,forms in v.items():
            nums=set()
            for form in forms:
                tid=tk.encode(form,add_special_tokens=False).ids
                assert len(tid)==1,(label,form)
                assert all(tk.encode(q['actual_input']+form,add_special_tokens=False).ids==q['input_ids']+tid for q in live.values())
                nums.update(tid)
            positions[label]=sorted(nums)
        assert len(set(sum(positions.values(),[])))==sum(map(len,positions.values()))
        token_ids[group]=positions
    items={q['id']:dict(name=q['noun'],cue=normal(q['noun']),family=q['family_id'],oldfit=id in fit,
                        word=q['case_id'],color=live[q['id'],'color']['case_id'])
           for id,q in live.items() if id[1]=='word'}
    wanted={r['cue'] for r in items.values()}
    tables=defaultdict(dict)
    denominators=defaultdict(set)
    form=defaultdict(set)
    with ZipFile(ZIP) as z:
        for sheet in ('AppendixA1','AppendixA2'):
            for r in forward_rows(z,sheet):
                if not r['Cues']:continue
                key=normal(r['Cues'])
                if key not in wanted:continue
                original=r['Cues'].strip()
                target=normal(r['Targets'])
                participants=int(r['Sample Size'])
                n=int(r['# Subjects Producing Target '])
                assert n>=2 and abs(n/participants-float(r['Forward Strength']))<=.0006
                assert target not in tables[(key,original)] or tables[(key,original)][target]==n
                tables[(key,original)][target]=n
                denominators[(key,original)].add(participants)
                if r['Cue Homograph? (Letter=Yes)'].strip():form[(key,original)].add(r['Cue Homograph? (Letter=Yes)'].strip())
    shapes={}
    for k,r in items.items():
        options=[a for a in tables if a[0]==r['cue'] and len(denominators[a])==1]
        if len(options)>1:
            options=[a for a in options if a[1].lower()==r['name'].lower()]
        if len(options)!=1:
            shapes[k]=r|dict(available=False,reason='缺直配 cue 或词形合并不唯一')
        else:
            chosen=options[0]
            counts={pool:{w:sum(tables[chosen].get(s,0) for s in spellings) for w,spellings in groups.items()}
                    for pool,groups in labels.items()}
            singleton_cap={pool:{w:sum(s not in tables[chosen] for s in spellings) for w,spellings in groups.items()}
                           for pool,groups in labels.items()}
            shapes[k]=r|dict(available=True,n=next(iter(denominators[chosen])),homograph=bool(form[chosen]),
                             basic_support=sum(counts['basic'].values())>0,basic_counts=counts['basic'],
                             counts=counts,singleton_cap=singleton_cap,
                             reported_mass=sum(tables[chosen].values()))
    covered=[(a,b) for a,b in pairs if shapes[a]['available'] and shapes[b]['available']]
    informative=[(a,b) for a,b in covered if shapes[a]['basic_counts']!=shapes[b]['basic_counts'] and
                 (shapes[a]['basic_support'] or shapes[b]['basic_support'])]
    fit_covered=sum(r['oldfit'] and r['available'] for r in shapes.values())
    capacity=dict(train=53,held=42,pairs_total=21,fit_covered=fit_covered,
         held_cues=sum(not r['oldfit'] and r['available'] for r in shapes.values()),
         pairs_complete=len(covered),pairs_with_differing_reported_hue_counts=len(informative),
         rows=len(shapes),verified_panels={g:len(v) for g,v in token_ids.items()},
         gate=fit_covered>=28 and len(covered)>=12 and len(informative)>=8,
         required=dict(fit=28,complete=12,informative=8),future_outcomes_read=False,new_forwards=0)
    save(D/'local-human-counts.json',shapes)
    save(D/'material.json',dict(status=capacity,pairs=covered,informative=informative,token_ids=token_ids,
         counts_sha=file_sha(D/'local-human-counts.json'),freeze=file_sha(D/'freeze.json'),utc=datetime.now(timezone.utc).isoformat()))
    save(D/'coverage.json',capacity)
    print(capacity,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='coverage':
        coverage()
