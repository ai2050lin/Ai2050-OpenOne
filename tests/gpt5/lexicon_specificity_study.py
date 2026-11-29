"""Register the vocabulary comparison before matching or reading held measurements."""
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
from lexicon_specificity_history import D, PREVIOUS, REQUEST, TARGET, ROOT, METHOD, TITLE, WHY, Client, checked_dir, file_sha, read, save
from unaided_colour_memory import digest, lines, validate_plan, MODEL, WORDNET, WN_SHA

ENTRY=Path(__file__).resolve()
DEPS=('lexicon_specificity_history.py','lexicon_specificity_material.py','lexicon_specificity_score.py')
RULE=dict(population='Only open previous 104 families, 53 fit, 47 old eligible; 104 reference, 208 paired direct prompts, prior failed long frame retained only with original output. Already exposed nouns; no untouched or independent new lockbox. Form family-disjoint held pairs in exact noun category, final token and absolute position. Sort IDs lexicographically within a stratum and take adjacent nonoverlapping pairs, omit odd last. At least 12 disjoint pairs, 24 families, 3 active strata. Human reference and request-domain membership are metadata. No outcome-based matching. Interprets specificity for these lexical inventories, not correctness of physical colour or storage.',
  material='Frozen before selection: 14 prior fine-colour senses. Three disjoint WordNet 3.0 non-colour English common noun lists, hash prefix mod3 pools. Exclude selected/excluded colour lemmas, basic colours, all prompt words and noun/adjective/verb senses or synset lemmas meeting fixed colour vocabulary regex. Keep lexical polysemy/glosses; semantic screening imperfect. Exact lower bare single token and same title token count, adjective availability, noun-sense bin 1/2–3/4+, length within one letter. By linear assignment within each pool minimise absolute difference in mean log probability in the 53 discovery reference prompts plus .15 per letter difference and .1 verb-status mismatch. Max gap per word 2.25 nats, common-support mean gap <=1.25 each, >=12 matched target words across every group. Always show unmatchable words. All selected spellings must append identically without changing the prefix on every original prefix. Zero corpus-wide frequency claim; this is model background propensity on discovery. Do not score held targets unless material passes.',
  endpoint='Per group use complete one-token lower-case words (all common-support words); separately describe title-case subset where all four lists have one complete uppercase-initial token. No forced multi-piece proxies. For each family compute per-word logp after the colour request minus after shape request. Center coordinates within each row; center and scale each word by training mean and standard deviation, recenter within row and normalize. Apply corresponding separate training transformation to the original alternative colour-question reference profile. The family own gain is cosine(delta, own reference) minus cosine(delta, other family reference), two directions averaged per disjoint pair. This quantifies increased alignment to another question about that object, not stability of the delta on a second independent request-pair. Limits include polysemy, prompt style and common basic hue.',
  gate='Primary lower only, original frame behaviour gate unchanged. Compare mean fine gain to zero and paired fine-minus-control gain to each of the three controls. Four contrasts all >=.05 cosine, 30,000 paired bootstrap draws over disjoint pairs, .025/4 two-tailed quantiles lower>0 and one-sided exact sign p<=.05/4 for each contrast after ignoring abs(diff)<=1e-10 ties. Equal pair weights, seed 3265, sign test tests median sign. Report upper/lower spellings separately, coverage and raw log probabilities. If passed, concerns word-list specificity only. No layer search, intervention or physical-object claim. Archive misses, prompts, training parameters, natural answers and empty views.',
  budget='CPU only. All complete first-step vocabulary fields already archived in 3262. 1 GiB scratch maximum. No new GPU or model forward. Claim of 24 independent externally substantiated real-object colour pairs remains separate.')


def freeze(token):
    if (D/'registration.json').exists():
        print(read(D/'registration.json')['id']);return
    checked_dir(D,1024**3,operation=TITLE)
    hist=read(D/'history.json')
    assert hist['queries'][0]['total']==0 and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    parent=read(PREVIOUS/'material.json')
    table=parent['table'];buckets=defaultdict(list)
    for k,v in table.items():
        if v['held']:
            buckets[(v['category'],v['end_token'],v['site'][-1])].append(k)
    pairlist=[];strata=[];unpaired=[]
    for group,members in sorted(buckets.items()):
        members.sort()
        if len(members)>=2:strata.append(list(group))
        pairlist.extend(list(zip(members[::2],members[1::2])))
        if len(members)%2:unpaired.append(members[-1])
    assert len({i for pair in pairlist for i in pair})==2*len(pairlist)
    assert len({table[k]['family'] for pair in pairlist for k in pair})==2*len(pairlist)
    save(D/'population.json',dict(table=table,words=parent['words'],pairs=pairlist,active_strata=strata,
                                 unpaired=unpaired,capture_index=read(TARGET/'capture.json')['index']))
    s=read(TARGET/'protocol.json')
    shutil.copyfile(TARGET/'questions.jsonl',D/'questions.jsonl')
    shutil.copyfile(REQUEST/'wordnet-license.txt',D/'wordnet-license.txt')
    code=file_sha(ENTRY);deps={n:file_sha(ENTRY.with_name(n)) for n in DEPS}
    p=s|dict(title=TITLE,objective=WHY,hypothesis='剔除通用概率偏移后，问色相对问形状的同物轮廓优势对细色词强于匹配非色词。',
        alternatives='一般词汇联想、属性请求统一偏移、问法、词频、分词、义项及类属差异。',principle=RULE['endpoint'],criteria=RULE['gate'],
        execution_args=['run'],entrypoint_sha256=code,analysis=dict(method_version=METHOD,selection=dict(rules=RULE,population=file_sha(D/'population.json'),
        history=file_sha(D/'history.json'),dependencies=deps,wordnet=WN_SHA,tokenizer=file_sha(MODEL/'tokenizer.json')),
        code_sha256=digest([code,deps]),scoring_sha256=deps['lexicon_specificity_score.py'],required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);save(D/'protocol.json',p)
    client=Client(token_file=token);pf=client.preflight(p);save(D/'preflight.json',pf)
    rid=hist['parents'][TARGET.name]['run']
    assert any(v['run_id']==rid and 'same_acquisition_key' in v['reasons'] for v in pf['matches'])
    assert not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=client.start(pf,'lexicon-specificity-'+digest(p)[:18],'analysis_only',WHY,rid)
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py')
    print(reg['id'],len(pairlist),'non-overlapping pairs',flush=True)


def run():
    from lexicon_specificity_material import discovery
    from lexicon_specificity_score import run as score
    s=read(D/'protocol.json')['analysis']['selection']
    assert all(file_sha(ENTRY.with_name(k))==v for k,v in s['dependencies'].items()) and file_sha(ENTRY)==read(D/'protocol.json')['entrypoint_sha256']
    assert file_sha(D/'population.json')==s['population'] and file_sha(D/'history.json')==s['history']
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Starting CPU discovery on 53 reference questions',flush=True)
        discovery()
        save(D/'lexicon-seal.json',dict(lexicons=file_sha(D/'lexicons.json'),population=file_sha(D/'population.json'),
                                       plan=read(D/'preflight.json')['plan_sha256']))
        print('Word lists and family pairs sealed; checking archived first-step scores.',flush=True)
        score()


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
