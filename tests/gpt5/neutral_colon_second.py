"""Freeze natural-colon cases, source identities, predictions and calibration policy."""
from collections import Counter,defaultdict
import hashlib,re,shutil,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from neutral_colon_history import D,METHOD,TITLE,WHY,SURVEY,EXTRA,CACHE,CONT
from b29_within_layout import ROOT,Client,read,rows,save,write_rows,file_sha,digest,validate_plan,runtime_identity,checked_dir
from within_class_colour import taxonomy, OUT as WORDNET, WN_SHA
from real_object_color_material import FRAMES,COLORS

RULE=dict(question='In untreated English bare frame 0 only, condition on original independent model output being exactly colon ID 25 (no leading space). Predict actual unrestricted second token class (11 basic colors incl grey, pure ASCII punctuation, or other). Keep other/noncolor, all ties and lexical spellings. Grounded colour only for post hoc scoring; repeated known senses never novel. Authoritative continuation layout frozen 12x64 BF16. Distinguish cases with intact native whole vocabulary from only a recorded generated token.',
 material='Use the two exposed historical 1421-name surveys and the 39 noun two-step replay. Select by natural first ID, never subsequent token or label. Two exact previously used bare frames. Prefer sense-identified VG to supplemental name-only trials then to CoDa with a single literal WordNet noun sense. Exclude names containing colour words, unresolved ambiguous labels, referents without a unique immediate nominal hypernym, and normalized forms assigned to multiple senses. Within each sense one prompt by survey priority then case ID. No downloads or sealed materials. Original 39 nouns and any with same immediate hypernym are forced to discovery. Remaining immediate hypernym families split by SHA-256 salt colon3251. Greedy round-robin by family hash, max two senses per family, max 144 per split. Group shared surface spelling before split by rejecting collisions. Use category WordNet lex file, span token count, plural s flag and character length in the nonidentity match. Cases remain previously exposed to varying degrees.',
 predictor='Only allowed identity predictor: eleven archived first-step colour-group logits from a different question, frame 1, for the exact same noun. No frame 0 scores or true second-step label or reference colour allowed as predictors. Use precomputed softmax over eleven scores. Across discovery senses compute empirical 13-class counts with symmetric +1 smoothing: common frame/colon baseline; category baseline with 12 global-prior pseudoexamples. Probability allotted to any colour in identity and matched baselines taken from same category baseline. Distribute that mass across eleven colours by frozen alternate-frame softmax. Matched other-noun control uses a discovery donor of same lexname, same frame0 noun token count and same plural-s flag, different immediate hypernym/name; choose nearest name length then stable hash. If missing, no matched comparison. Freeze entire split and alternate scores before main acquisition. Using observed alternate native activations means conditional identity-side prediction, not prediction from spelling alone.',
 gate='To acquire missing full vocabularies require >=24 different immediate-parent families in each of discovery and holdout before outcomes. If capacity insufficient, keep existing measured second tokens and vocab, report quantitative upper bound per source/split and missing fields; do not run GPU. First-step verification for new forward requires exact original unrestricted colon ID=25 and eleven grouped score max absolute drift <=.25 (BF16 original survey batch vs fixed present shape), followed by true extended input with that ID, greedy second decoder position. Exact-parent reuse only for same tokens and format in verified archives. For main comparison require >=24 eligible families per split, >=24 matched holdout families, >=3 distinct actually selected colours each across >=3 holdout families, >=12 matched families with differing identity versus matched-donor colour-class prediction. Predict 13 classes, not restricted forced choice. Heldout eligible comparisons include ambiguous top ties using native argmax plus sensitivity excluding ties. Family-equal mean log loss true class. Identity must outperform all 3 baselines in family mean with simultaneous family-bootstrap (50k, seed 3251, two-sided 99% familywise using Bonferroni). Also require higher forced colour accuracy for naturally colour-leading holdout examples than class and matched donors. Never use alternate-form correctness for selection. Minimum material and conditional prediction do not establish true object memories; retain original 24 independent verified real identity pairs for that claim.',
 budget='At most 288 untreated questions, two 12x64 CUDA sweeps for new missing fields, second full logits plus winner, runner and output text. Reuse actual recorded full free answers where available, no forced colon, no new 32-step run. <=1.2GiB disk, reserve 20GiB.')
def order(s):
    return hashlib.sha256(('colon3251/'+str(s)).encode('utf8')).hexdigest()
def normalized(n):return ' '.join(re.findall('[a-z0-9]+',n.lower()))
def raw_output(r):
    return r['top'] if isinstance(r['top'],int) else r['top'][0]
def features(r):
    s=r['scores'];return s[:11] if isinstance(s[0],(int,float)) else s[0][:11]

def select():
    receipt=read(D/'history.json')
    assert receipt['queries'][0]['total']==0 and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    index,syn,_,_=taxonomy();lemma=defaultdict(set)
    for key,off in index.items():lemma[normalized(key.rsplit('.n.',1)[0])].add(off)
    with ZipFile(WORDNET/'wordnet.zip') as z:
        lex={s.split()[0]:s.split()[1] for s in z.read('wordnet/data.noun').decode('ascii').splitlines() if s and not s.startswith(' ')}
        (D/'wordnet-license.txt').write_bytes(z.read('wordnet/LICENSE'))
    known={q['sense'] for q in rows(CACHE/'questions.jsonl')}; old_fam={par for s in known for par in syn[index[s]][1]}
    all_names=set();pool=[];counts=Counter();collisions=defaultdict(set)
    for name,loc in [('survey',SURVEY),('extra',EXTRA)]:
        qq=rows(loc/'questions.jsonl');rr={r['case_id']:r for r in rows(loc/'case_results.jsonl')}
        by={(q['family_id'],q['frame']):q for q in qq if q.get('assignment','name')=='name'}
        for (fam,frame),q in by.items():
            if frame!=0:continue
            k=q['case_id'];noun=q['noun'];norm=normalized(noun)
            all_names.add(norm);counts[name+'/original']+=1
            other=by.get((fam,1));r=rr[k]
            assert q['prompt']==r['input']==FRAMES[0].format(noun=noun)
            if not other or other['prompt']!=FRAMES[1].format(noun=noun):counts['no other frame']+=1;continue
            s=fam if fam in index else None
            offset=index.get(fam)
            if not s and len(lemma[norm])==1:offset=next(iter(lemma[norm]))
            if offset:collisions[norm].add(offset)
            if raw_output(r)!=25:counts[name+'/other first']+=1;continue
            counts[name+'/colon']+=1
            if set(norm.split())&set(COLORS+['grey']):counts['colour word in noun']+=1;continue
            if offset is None:counts['unresolved sense']+=1;continue
            pars=sorted(set(syn[offset][1]))
            if len(pars)!=1:counts['no unique immediate hypernym']+=1;continue
            alt=rr[other['case_id']];assert alt['input']==other['prompt'] and len(features(alt))==11
            pool.append(dict(case_id=k,sense=s or syn[offset][0][0]+'@'+offset,offset=offset,noun=noun,normalized=norm,family=pars[0],category=lex[offset],
                prompt=q['prompt'],input_ids=q['input_ids'],span=q['span'],frame=0,token_length=len(q['span']),plural=norm.endswith('s'),
                parent=name,rank=(0 if q.get('source')=='VG' else 1 if name=='extra' else 2),first=25,first_scores=features(r),other_case=other['case_id'],
                other_input=other['prompt'],other_first=raw_output(alt),other_scores=features(alt),reference=q['label'],previously_known=s in known))
    selected={};bins=defaultdict(lambda:defaultdict(list))
    for q in sorted(pool,key=lambda r:(r['rank'],r['case_id'])):
        if len(collisions[q['normalized']])!=1:counts['name maps to multiple senses']+=1;continue
        if q['offset'] in selected:counts['duplicate sense']+=1;continue
        selected[q['offset']]=q;family=q['family']
        q['split']='discovery' if family in old_fam or int(order(family)[:8],16)%2==0 else 'holdout'
        bins[q['split']][family].append(q)
    used=[]
    for split,families in bins.items():
        ranked=[sorted(families[f],key=lambda q:order(q['offset'])) for f in sorted(families,key=order)]
        take=[ls[i] for i in range(2) for ls in ranked if i<len(ls)][:144];used+=take
        counts[split+'/available_families']=len(ranked);counts[split+'/selected_families']=len({x['family'] for x in take})
    assert not {q['family'] for q in used if q['split']=='discovery'}&{q['family'] for q in used if q['split']=='holdout'}
    assert all(not q['previously_known'] for q in used if q['split']=='holdout')
    return used,dict(counts),len(all_names)

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    qs,counts,nn=select()
    assert qs
    write_rows(D/'questions.jsonl',qs);key=file_sha(D/'questions.jsonl')
    gate=all(counts.get(s+'/selected_families',0)>=24 for s in ('discovery','holdout'))
    save(D/'frame.json',dict(rules=RULE,count=counts,names=nn,acquire_if_missing=gate,selected=len(qs),wordnet_sha=WN_SHA))
    h=read(D/'history.json')
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ['neutral_colon_history.py','neutral_colon_second.py','neutral_colon_run.py','neutral_colon_score.py']}
    base=read(CACHE/'protocol.json');entry=file_sha(Path(__file__))
    plan=base|dict(title=TITLE,objective=WHY,principle=RULE['predictor'],criteria=RULE['gate'],hypothesis='在自然首冒号固定后，另一种问法上同一物名的颜色得分能预报第二步的实际选词，超过三种冻结基线。',alternatives='冒号只改变格式，类别先验、词形或其他续写已能解释预测。',entrypoint_sha256=entry,execution_args=['run'],
        dataset=base['dataset']|dict(id=METHOD,case_count=len(qs),content_sha256=key,questions_file_sha256=key,exposure=RULE['material'],split_manifest_sha256=file_sha(D/'frame.json')),
        acquisition=base['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=key,entrypoint_sha256=entry,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),
            generation=dict(script_args=['run'],shape=[12,64],greedy=True,max_new_tokens=2),capture=dict(layers=[39],targets=[],readouts=['second token'],boundary='Only native final logits for exact natural colon, never a forced token. Existing exposed responses retained.')),
        analysis=base['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=deps,parents={k:v['receipt'] for k,v in h['parents'].items()}),code_sha256=digest(deps),scoring_sha256=deps['neutral_colon_score.py']))
    validate_plan(plan);save(D/'protocol.json',plan);client=Client(token_file=token);pf=client.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    # The joined question and measurement manifest has its own identity across four parent runs.
    reg=client.start(pf,'neutral-colon-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py');print(reg['id'],gate,counts,len(qs),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    else:
        from neutral_colon_run import run
        run()
