"""Audit exact-input reference disagreement and verified alias capacity in option-free object questions."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from unittest.mock import patch

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE = REPO/'tests/gpt5'
sys.path[:0] = [str(HERE),str(HERE.parent/'glm5'),str(REPO)]
import object_colour_matched_routes as prior
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
    parent_receipt,read,readback,save,validate_plan,write_questions)

ATLAS, PANEL = prior.ATLAS, prior.OUT
OUT = prior.BASE/'unaided_colour_identity_controls_v1'
METHOD = 'unaided-colour-identity-controls.v1'
RUN = 'unaided-colour-identity-controls-v1'
SCRIPT = Path(__file__).resolve()
VIEW = HERE/'unaided_colour_identity_controls.html'
QA = HERE.parent/'gpt5_temp/check_unaided_identity.cjs'
RULE = dict(
    question='For identical text and ordered input IDs, how often do human-typicality and photo-frequency references change the target colour? Can distinct names independently evidenced for one WordNet sense be compared under the same two unprompted wordings?',
    material='Only the previously open ATLAS inputs referenced in the previous material audit. Exclude previously reserved VG parent classes, overt colour words, nonmatching templates, ambiguous duplicate names within a source, missing noun sense or ordinary hypernym, and unresolved rows. Keep human lexical first sense explicitly provisional when a noun has >1 noun sense. Match photo sense through original synset ID and WordNet lemma. Compare two original frames separately. Retain the two source distributions, their respective support, and raw vote/frequency method. Reference is unique argmax, ties unresolved. High confidence = top share >=0.60 and lead >=0.15 independently in both, plus >=25 images. Include named weaker controls descriptively with cause. Do not count two observations of the same input as independent.',
    identity='Exact-input controls require identical noun string, full prompt AND ordered tokenizer IDs of both frames; stratify same WordNet sense (strict human monosemy vs provisional), different senses, and ties. Separately enumerate different noun strings attested as aliases of the same sense, both with strong concordant references and identical pre/post noun context and same token length in both frames, with strict sense evidence on both names. Keep failed joins, cross-source dependency and ambiguity. Collapse identical alias names and repeated surfaces per sense. No cases sourced from sealed sets.',
    measurement='Tabulate stable or changed actual first token across frames; count exact first-word match with each source separately on identical questions and split by agreed/conflicting targets. Colour groups and formatting token definitions unchanged. Native technical check on both sources for identical text: report first IDs, max abs differences of recorded B26/H36 pre-O and B36/B39 G/U/A plus model scores. Preserve every mismatch; on any numerical difference do not treat that pair as bitwise-interchangeable. If they match, a change of success under relabelling is measurement sensitivity. Same model behavior may differ from either reference.',
    gate='A causal or prospective claim still requires >=64 independently verified new human families, >=24 eligible shape pairs and the earlier frozen behavior/prediction gates. Only nominate an alias generalization design if >=24 distinct strict equal-length senses with different noun strings. Report family and parent counts at each step and separate literal different-sense cases. No training, intervention or GPU expenditure. No colour mechanism claim from duplicate inputs.')


def search():
    cli = Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    matches = {}
    for typ,term in [('method',METHOD),('q','同物异名'),('q','异色物对'),('q','照片'),('q','同名')]:
        data=cli.request('/runs?'+urlencode({typ:term,'limit':100}))
        matches[term]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    sources={}
    for folder,names in [(PANEL,('material-freeze.json','wordnet.zip','matching-before-outcomes.json','protocol.json')),
                         (ATLAS,('questions.jsonl','photo-classes.jsonl','case_results.jsonl','native.npz','protocol.json','test.py')),
                         (prior.BASE/'white_report_instruction_cross_v1',('conclusion.json',))]:
        sources[folder.name]=parent_receipt(cli,folder,names)
    assert all(p['status']=='current_center_verified' for p in sources.values())
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,sources=sources))
    print('Verified private source receipts and similar tests.',flush=True)


def material():
    previous=read(PANEL/'material-freeze.json')
    accepted={x['key']:x for x in previous['items']}
    rejected={r['source']+'|'+r['id']:r['reasons'] for r in previous['excluded']}
    imgs={r['id']:r['images'] for r in prior.lines(ATLAS/'photo-classes.jsonl')}
    groups=defaultdict(list)
    for q in prior.lines(ATLAS/'questions.jsonl'):
        groups[q['source']+'|'+q['id']].append(q)
    assert set(groups)==set(accepted)|set(rejected)
    with patch.object(prior,'SIB',PANEL):
        names,entries=prior.taxonomy()
    items={}
    for key,pair in sorted(groups.items()):
        reasons=rejected.get(key,[])
        if set(reasons)-{'reference_strength','image_support'}:
            continue
        a,b=sorted(pair,key=lambda q:q['frame'])
        assert a['frame']==0 and b['frame']==1 and a['noun']==b['noun'] and a['label']==b['label']
        src=a['source']; noun=a['noun']; lemma=noun.lower().replace(' ','_')
        if src=='VG':
            head,_,sense=a['id'].rsplit('.',2)
            off=names[head][int(sense)-1]
        else:
            off=names[lemma][0]
        ent=entries[off]
        assert lemma in ent['lemmas'] and len(ent['parents'])==1
        strict=src=='VG' or len(names[lemma])==1
        label=np.asarray(a['label'])
        rank=label.argsort(kind='stable')[::-1]
        unique=label[rank[0]]>label[rank[1]]
        signature=digest([(q['input_ids'][:q['span'][0]],q['input_ids'][q['span'][-1]+1:],len(q['span'])) for q in (a,b)])
        items[key]=dict(key=key,source=src,noun=noun,offset=off,parent=ent['parents'][0],strict_sense=strict,
            definition=ent['definition'],ids=[a['case_id'],b['case_id']],word_senses=len(names[lemma]),
            top=prior.COLORS[rank[0]] if unique else None,support=float(label[rank[0]]),lead=float(label[rank[0]]-label[rank[1]]),
            distribution=a['label'],images=imgs[a['id']] if src=='VG' else None,strong=key in accepted,reason=reasons,
            geometry=signature,input_signature=digest([(q['prompt'],q['input_ids']) for q in (a,b)]))
        if key in accepted:
            assert accepted[key]['colour']==items[key]['top'] and accepted[key]['offset']==off
    nouns=defaultdict(list);senses=defaultdict(list)
    for r in items.values():
        nouns[r['noun']].append(r)
        senses[r['offset']].append(r)
    literal=[];aliases=[]
    for name,rs in sorted(nouns.items()):
        if len(rs)==1:
            continue
        a,b=sorted(rs,key=lambda r:r['source'])
        assert a['source']=='CoDa' and b['source']=='VG'
        if a['input_signature']!=b['input_signature']:
            raise ValueError('Homographic inputs diverge across sources: '+name)
        literal.append(dict(keys=[a['key'],b['key']],noun=name,
            sense='different' if a['offset']!=b['offset'] else ('strict' if a['strict_sense'] else 'provisional'),
            strong=a['strong'] and b['strong'],reference='unresolved' if None in (a['top'],b['top']) else
                ('agree' if a['top']==b['top'] else 'conflict')))
    for sense,items_for_sense in sorted(senses.items()):
        for a,b in combinations(sorted(items_for_sense,key=lambda r:r['key']),2):
            if a['noun']==b['noun']:
                continue
            missing=[]
            if not (a['strict_sense'] and b['strict_sense']):missing.append('sense_provisional')
            if not (a['strong'] and b['strong']):missing.append('reference_weak')
            if a['top'] is None or a['top']!=b['top']:missing.append('modal_reference_mismatch_or_tie')
            if a['geometry']!=b['geometry']:missing.append('unequal_token_geometry')
            aliases.append(dict(sense=sense,keys=[a['key'],b['key']],nouns=[a['noun'],b['noun']],
                                sources=[a['source'],b['source']],reasons=missing))
    return dict(items=items,literal=literal,aliases=aliases,excluded=rejected,
                question_source='Native parent IDs in original order; selection reads only external references and inputs.')


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert not (OUT/'registration.json').exists() and proof['matches'][METHOD]['total']==0
    assert cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    catalogue=material()
    save(OUT/'material.json',catalogue)
    plan=read(ATLAS/'protocol.json')
    policy=dict(rules=RULE,parents=proof['sources'],material=file_sha(OUT/'material.json'),gpu_seconds=0,
                code={p.name:file_sha(p) for p in (SCRIPT,VIEW,QA)})
    plan.update(title='无档案同名同题的两种颜色参照与同义异名容量',objective=RULE['question'],
                hypothesis='Exact-input models can receive different pass/fail labels when the external reference changes. Equal-length same-sense aliases independently constrain lexical identity.',
                alternatives='Different senses, disputed referents, weak modes, tokenization or compute geometry can cause apparent disagreement.',
                criteria=RULE['gate'],principle=RULE['measurement'],
                analysis=dict(method_version=METHOD,selection=policy,code_sha256=digest(policy['code']),scoring_sha256=digest(RULE),
                              required_artifact_roles=['questions','case_results','results','log','native_field','reproducibility','script','protocol']))
    validate_plan(plan)
    pre=cli.preflight(plan)
    parent=proof['sources'][ATLAS.name]['run_id']
    assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
    save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
    reg=cli.start(pre,RUN,'analysis_only','保持同一输入与原模型实测，分别核对人类典型色和照片主色改变判分的频率，筛查真异名的等长容量。',parent)
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)
    print('Frozen and registered; same parent acquisition.',flush=True)


def count_table(pairs):
    d=defaultdict(Counter)
    for r in pairs:
        d[r['sense']+('/strong' if r['strong'] else '/other')][r['reference']]+=1
    return {k:dict(v) for k,v in d.items()}


def compute():
    plan=read(OUT/'protocol.json');policy=plan['analysis']['selection']
    assert digest(plan)==read(OUT/'registration.json')['plan_sha'] and file_sha(OUT/'material.json')==policy['material']
    assert all(file_sha(p)==policy['code'][p.name] for p in (SCRIPT,VIEW,QA))
    m=read(OUT/'material.json');items=m['items']
    qs={q['case_id']:q for q in prior.lines(ATLAS/'questions.jsonl')}
    results={r['case_id']:r for r in prior.lines(ATLAS/'case_results.jsonl')}
    cfg=read(ATLAS/'protocol.json')['analysis']['selection']
    names=cfg['colors'];assert names==prior.COLORS
    palette={tid:c for c,group in zip(names,cfg['choices']) for tid in group}
    strong=defaultdict(lambda:defaultdict(Counter))
    for obj in items.values():
        if obj['strong']:
            tops=[results[i]['top'] for i in obj['ids']]
            stat=strong[obj['source']][obj['top']]
            stat['objects']+=1
            stat['same_first_id']+=tops[0]==tops[1]
            stat['both_reference_first_colour']+=all(palette.get(t)==obj['top'] for t in tops)
    pairs=[];raw={};exact={}
    with np.load(ATLAS/'native.npz',allow_pickle=False) as z:
        vectors={k:z[k] for k in ['head128','gua36','gua39']}
        indices={k:i for i,k in enumerate(z['case_ids'].tolist())}
        linked={key for pair in m['literal']+m['aliases'] for key in pair['keys']}
        for key in sorted(linked):
            for cid in items[key]['ids']:
                q=qs[cid];r=results[cid];j=indices[cid]
                assert q['prompt']==r['input'] and r['native_row']==j
                raw[cid]=dict(case_id=cid,key=key,frame=q['frame'],top=r['top'],word=r['output'],colour=palette.get(r['top']),
                    scores=r['scores'],answer_position=len(q['input_ids'])-1,answer_token_id=q['input_ids'][-1],
                    **{k:a[j].tolist() for k,a in vectors.items()})
        for frozen in m['literal']:
            a,b=[items[x] for x in frozen['keys']]
            frames=[]
            for i,(left,right) in enumerate(zip(a['ids'],b['ids'])):
                assert qs[left]['input_ids']==qs[right]['input_ids'] and qs[left]['prompt']==qs[right]['prompt']
                x,y=raw[left],raw[right]
                fields={k:np.array_equal(v[indices[left]].view(np.uint32),v[indices[right]].view(np.uint32)) for k,v in vectors.items()}
                delta={k:float(np.max(np.abs(v[indices[left]]-v[indices[right]]))) for k,v in vectors.items()}
                scores_equal=x['scores']==y['scores']
                frames.append(dict(ids=[left,right],frame=i,raw_fields_identical=all(fields.values()),identical_by_field=fields,max_abs_delta=delta,
                    score_groups_identical=scores_equal,max_score_delta=float(np.max(np.abs(np.subtract(x['scores'],y['scores'])))),
                    first_id_identical=x['top']==y['top'],
                    human_correct=None if a['top'] is None else x['colour']==a['top'],
                    photo_correct=None if b['top'] is None else y['colour']==b['top']))
            pairs.append(frozen|dict(refs=[a['top'],b['top']],frames=frames))
    for label,group in [('all',pairs),('same_sense',[r for r in pairs if r['sense']!='different']),
                        ('strict_strong',[r for r in pairs if r['sense']=='strict' and r['strong']]),
                        ('same_sense_strong',[r for r in pairs if r['sense']!='different' and r['strong']])]:
        flat=[f for r in group for f in r['frames']]
        resolved=[f for f in flat if f['human_correct'] is not None and f['photo_correct'] is not None and f['first_id_identical']]
        exact[label]=dict(names=len(group),questions=len(flat),same_id=sum(f['first_id_identical'] for f in flat),
            equal_native=sum(f['raw_fields_identical'] for f in flat),equal_scores=sum(f['score_groups_identical'] for f in flat),
            fully_equal=sum(f['first_id_identical'] and f['score_groups_identical'] and f['raw_fields_identical'] for f in flat),
            score_max=max((f['max_score_delta'] for f in flat),default=None),
            native_max={k:max((f['max_abs_delta'][k] for f in flat),default=None) for k in vectors},
            resolved_with_same_first=len(resolved),human_only=sum(f['human_correct'] and not f['photo_correct'] for f in resolved),
            photo_only=sum(f['photo_correct'] and not f['human_correct'] for f in resolved),
            both=sum(f['photo_correct'] and f['human_correct'] for f in resolved))
    valid_aliases=[r for r in m['aliases'] if not r['reasons']]
    alias_results=[]
    for pair in m['aliases']:
        a,b=[items[x] for x in pair['keys']]
        frames=[]
        for i,(left,right) in enumerate(zip(a['ids'],b['ids'])):
            x,y=raw[left],raw[right]
            frames.append(dict(ids=[left,right],frame=i,same_first_id=x['top']==y['top'],
                both_reference=(x['colour']==a['top'] and y['colour']==b['top'])
                if a['top'] is not None and a['top']==b['top'] else None))
        alias_results.append(pair|dict(frames=frames,refs=[a['top'],b['top']]))
    write_questions(OUT/'alias-results.jsonl',alias_results)
    conclusion=dict(literal=count_table(pairs),identity=exact,aliases=dict(candidate_pairs=len(m['aliases']),
        candidate_senses=len({r['sense'] for r in m['aliases']}),eligible_pairs=len(valid_aliases),
        eligible_senses=len({r['sense'] for r in valid_aliases}),eligible_parents=len({items[r['keys'][0]]['parent'] for r in valid_aliases}),
        reason_counts=dict(Counter(s for r in m['aliases'] for s in r['reasons']))),
        stable_by_colour=strong,unresolved='Native archive has answer position only; no authenticated same-input shape references or complete generation. No new human families. Earlier 64/24 material gate remains closed.',
        causal=False,gpu_seconds=0)
    save(OUT/'conclusion.json',conclusion)
    write_questions(OUT/'case_results.jsonl',pairs)
    write_questions(OUT/'questions.jsonl',[qs[k] for k in sorted(raw)])
    write_questions(OUT/'native.jsonl',[raw[k] for k in sorted(raw)])
    lib=REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf-8').replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    data=dict(pairs=pairs,aliases=alias_results,items={k:v for k,v in items.items() if k in linked},raw=raw,
              questions={c:qs[c]['prompt'] for c in raw},units=cfg['units'])
    (OUT/'identity-3d.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf-8')
    print('Compared',len(pairs),'identical-input names. Eligible alias senses:',conclusion['aliases']['eligible_senses'],flush=True)


def archive():
    qa=read(OUT/'browser-check.json')
    assert qa['verified']
    files={'questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results','conclusion.json':'results',
           'native.jsonl':'native_field','alias-results.jsonl':'case_results','runtime.log':'log','identity-3d.html':'derived'}
    for name in ('centre-search.json','preflight.json','registration.json','material.json','browser-check.json'):
        files[name]='reproducibility'
    for path in (SCRIPT,VIEW,QA):
        shutil.copyfile(path,OUT/path.name);files[path.name]='script' if path==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed',
        '实测相同输入的两类参照和逐题原值、弱或冲突参照、原场不一致以及异名材料缺口。')
    readback(center,OUT,RUN,receipt)
    print('Private readback:',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,128*2**20,operation='无色词物名的参照与别名复核')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
