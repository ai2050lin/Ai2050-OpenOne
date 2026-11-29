"""Measure whether two independent caption descriptions supply usable true aliases."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from flickr_artifact_sources import D,DUAL,WHY,METHOD,SIB,SOURCE,ROOT,Client,checked_dir,read,save,file_sha
from within_class_colour import COLORS, WN_SHA, digest, normalized, taxonomy, validate_plan, write_lines
from bird_part_measure import CUES

ENTRY=Path(__file__).resolve()
RULE=dict(
    source='Author training image ID list only. Omit their list of unrelated sentences (one-based). No validation/test image, old photo reserve or plant reserve outcomes. Image ID plus co-reference chain, exactly one distinct positive-area box, no scene/no-box entries. Require names from two DISTINCT caption indices, same chain and exact box. Caption author identities are unavailable. Independent groundings are not a second human colour judgement. All observations here are human caption/box annotations, not measured reflectance.',
    names='Exact minimal noun phrases: lower-case casefold, optional a/an/the/this/that/some, optional one directly attached basic colour (gray/grey normalised), then entire WordNet noun term. No trailing clause/higher head/colour cue in noun. Tags must include clothing, vehicles, instruments or other; skip people, bodyparts, animals and scene. Resolve inflection with WordNet noun.exc and standard noun suffix rules. Require distinct underlying lemmas (no inflection-only), no shared name word and exactly one common WordNet noun sense, a descendant of artifact.n.01. Require exactly one direct ordinary noun hypernym and no instance hypernym for group assignment. Therefore counts are bounded by the stated grammar, not a ceiling for all descriptions. Report occurrences where one name in isolation has additional senses. Do not infer aliases merely from WordNet.',
    reference='For each alias pair in one grounded chain, examine direct colour annotations in licensed minimal phrases that resolve to that sense. Require at least one of those captions to give a basic colour and no conflicting basic colour on the same chain for strict reference. Count separately >=2 concordant different captions with colour. Each image is one observational unit per name-pair; images with mixed colours across objects have distributed mass. Same sense may have multiple attested pairs; prefer most distinct concordant-colour images then alias pair in sorted order. Repeated mentions do not increase image count.',
    exposure='Exclude known previous VG/CoDa Qwen sense or name and ALL 100 direct-parent families in earlier photo matching manifest using IDs only, including its old holdback. No old sealed answers opened. Report feasible optimistic upper bounds BEFORE any exposure filtering; if these are already below threshold, missing historical prompt packages cannot promote eligibility. If initial capacity sufficient, audit ALL remaining candidate names/full prompts against published same-snapshot history before any new collection.',
    gate='Within a source image hash parity, each sense/alias pair needs >=8 total distinct single-colour images, >=3 in each half and same unique modal colour in both; its two names must co-refer in >=2 distinct images. No dominant-share floor. Compare two such senses with same immediate parent, four distinct non-overlapping name-word sets, different reference modes. One independent pair per direct parent. Report subcounts with one alias-linked image and families containing any two dual-named senses before colour stability/exposure. Require >=34 eligible disjoint parents to allocate 12 calibration and 22 evaluation (nominal 87% power for a .80 win probability vs .50 with cutoff 16/22). Record pre/post exposure and evidence loss. Missing annotation is unknown; insufficient material ends this model test.',
    next='If materials pass, freeze two names x two objects x new frames with no colour in input and preregister the separate full-generation experiment. Compare cross-alias eleven-colour centered model score contrast against same-name, sibling swap, spelling, external prior and matched-output-norm baselines. Report free answers through EOS separately; original-residual equal-dose interventions require behaviour/measurement gates in independent families. If material fails, run no neural intervention, keep counterexamples and source IDs.',
    resource='CPU archive only; <=420 MiB new disk, stream ZIP/XML without extracting or copying images or whole captions. Save image/region/caption indexes, measured terms and colour codes; public source version + SHA for re-extraction.')
TAGS={'clothing','vehicles','instruments','other'}
BLOCK={'people','bodyparts','animals','scene','notvisual'}
PAT=re.compile(r'\[/EN#(\d+)((?:/[^\s\]]+)+)\s+([^\]]+)\]')
DETERMINER={'a','an','the','this','that','some'}
COLOUR={k:k for k in COLORS}|{'grey':'gray'}


def register(token):
    checked_dir(D,420*2**20,operation='冻结同框同物跨描述研究')
    source=read(D/'source.json');history=read(D/'history.json')
    assert not history['matches'][0]['total'] and file_sha(SIB/'wordnet.zip')==WN_SHA
    assert all(file_sha(D/k)==v['sha256'] for k,v in source['files'].items())
    qs=[dict(case_id='flickr30k-train-alias-capacity',question='不同描述在同一个实物框内用了哪些不同名称，颜色证据足以支持多少新的近类异色物对？',
             archive=source['files']['annotations.zip']['sha256'],split='author train only')]
    write_lines(D/'questions.jsonl',qs)
    old=read(DUAL/'protocol.json');code=file_sha(ENTRY);qsha=file_sha(D/'questions.jsonl')
    sig=dict(source=file_sha(D/'source.json'),history=file_sha(D/'history.json'),wordnet=WN_SHA,criteria=RULE)
    plan=old|dict(title='同一实物框的跨描述真名与颜色：Flickr30K 制品家族材料容量',objective=WHY,
        principle=RULE['source'],hypothesis='从独立描述对齐真实物品后，四名称的同类异色对能提供足够新家族。',alternatives=RULE['names'],
        criteria=RULE['gate'],entrypoint_sha256=code,execution_args=['analyse'],family_ids=['real-object-color','object-alias-four-way'],
        dataset=dict(id=METHOD,revision=source['revision'],case_count=1,content_sha256=qsha,questions_file_sha256=qsha,
            split_manifest_sha256=source['files']['train.txt']['sha256'],exposure=RULE['exposure']),
        acquisition=old['acquisition']|dict(model_id='Flickr30K Entities + Princeton WordNet 3.0 (CPU)',model_snapshot=digest(source),
            tokenizer_sha256=WN_SHA,entrypoint_sha256=code,code_sha256=code,inputs_sha256=qsha,seed=3191,
            precision='integer counts and image-weighted float64',capture=dict(layers=['external annotation'],readouts=['caption chain','object box','literal colour'],
                boundary='A literal grounded noun phrase on the official train images, with its source caption number and exact box.')),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=sig,
            required_artifact_roles=['questions','results','case_results','evidence']))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'flickr-alias-'+digest(plan)[:18],'new_acquisition',WHY,history['parents'][DUAL.name]['id'])
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py');print('Registered',reg['id'],flush=True)


def lexicon():
    index,syn,canonical,_=taxonomy()
    @lru_cache(None)
    def artefact(off):
        return off==index['artifact.n.01'] or any(artefact(p) for p in syn[off][1])
    lookup=defaultdict(set); canonical_names={}
    for off,record in syn.items():
        for value in record[0]:
            term=normalized(value)
            if term:lookup[term].add(off)
    with ZipFile(SIB/'wordnet.zip') as z:
        exceptions={p[0]:p[1:] for l in z.read('wordnet/noun.exc').decode('ascii').splitlines() if (p:=l.split())}
    @lru_cache(None)
    def term(surface):
        words=surface.split();last=words[-1];forms={surface}
        for ending,new in [('s',''),('ses','s'),('ves','f'),('xes','x'),('zes','z'),('ches','ch'),('shes','sh'),('men','man'),('ies','y')]:
            if last.endswith(ending):forms.add(' '.join(words[:-1]+[last[:-len(ending)]+new]))
        forms.update(' '.join(words[:-1]+[e]) for e in exceptions.get(last,[]))
        result=defaultdict(set)
        for f in forms:
            for off in lookup.get(f,()):result[off].add(f)
        return result
    return syn,canonical,artefact,term


def phrase(raw,term):
    words=raw.lower().strip().split()
    if words and words[0] in DETERMINER:words=words[1:]
    col=COLOUR.get(words[0]) if words else None
    if col:words=words[1:]
    if not words or not re.fullmatch(r"[a-z]+(?:[-' ][a-z]+)*",' '.join(words)):return None
    noun=normalized(' '.join(words))
    if any(w in CUES for w in noun.split()) or not term(noun):return None
    return noun,col


def old_ids():
    names=set();senses=set()
    # Read only metadata fields of published names, never old question/answer strings or neural fields.
    for line in (SOURCE/'questions.jsonl').open('rb'):
        for key,values in [('noun',names),('family_id',senses)]:
            m=re.search(rb'"'+key.encode()+rb'"\s*:\s*"([^"\\]*)"',line)
            if m:values.add(m.group(1).decode('utf8').lower())
    earlier=read(SIB/'matching-before-outcomes.json')
    return names,senses,{r['parent'] for r in earlier['pairs']}


def analyse():
    plan=read(D/'protocol.json');sel=plan['analysis']['selection']
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and digest(RULE)==plan['analysis']['scoring_sha256']
    assert all(file_sha(D/(key+'.json'))==sel[key] for key in ('source','history'))
    assert all(file_sha(D/k)==v['sha256'] for k,v in read(D/'source.json')['files'].items()) and file_sha(SIB/'wordnet.zip')==WN_SHA
    assert read(D/'registration.json')['state']=='running'
    hist=read(D/'history.json')
    for d,key in [(SOURCE,'questions.jsonl'),(SIB,'matching-before-outcomes.json')]:
        assert file_sha(d/key)==hist['parents'][d.name]['files'][key]
    syn,canonical,artifact,term=lexicon();prior_names,prior_senses,prior_parents=old_ids()
    images=(D/'train.txt').read_text('utf8').split();assert len(images)==len(set(images))
    ignore={tuple(l.split()) for l in (D/'UNRELATED_CAPTIONS').read_text('utf8').splitlines() if l and not l.startswith('#')}
    counts=Counter();observations=[];by_pair=defaultdict(list);start=time.perf_counter()
    with ZipFile(D/'annotations.zip') as z,(D/'output.log').open('w',encoding='utf8') as log:
        def progress(i):
            elapsed=time.perf_counter()-start
            msg=f'Annotation scan {i}/{len(images)}, elapsed {elapsed:.1f}s, ETA {elapsed*(len(images)-i)/i if i else 0:.1f}s'
            print(msg,file=log,flush=True);print(msg,flush=True)
        progress(0)
        for i,image in enumerate(images,1):
            lines=z.read('Sentences/'+image+'.txt').decode('utf8').splitlines()
            boxes=defaultdict(set);no_box=set()
            root=ET.fromstring(z.read('Annotations/'+image+'.xml'))
            for obj in root.findall('object'):
                ids=[n.text for n in obj.findall('name')];bbox=obj.find('bndbox')
                if bbox is None:
                    no_box.update(ids);continue
                coords=tuple(int(bbox.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
                for ident in ids:boxes[ident].add(coords)
            mentions=defaultdict(list)
            for ci,line in enumerate(lines,1):
                if (image,str(ci)) in ignore:counts['unrelated_captions_ignored']+=1;continue
                counts['captions']+=1
                for pi,match in enumerate(PAT.finditer(line),1):
                    ident,types,raw=match.groups();tags=set(types.strip('/').split('/'));counts['mentions']+=1
                    if ident=='0' or not tags&TAGS or tags&BLOCK:continue
                    counts['mentions_allowed_type']+=1
                    if len(boxes[ident])!=1 or ident in no_box:continue
                    box=next(iter(boxes[ident]))
                    if box[2]<=box[0] or box[3]<=box[1]:continue
                    counts['mentions_single_box']+=1
                    pair=phrase(raw,term)
                    if pair:mentions[ident].append((ci,pi,*pair))
            for ident,ms in mentions.items():
                counts['parsed_single_box_chains']+=1
                possible={}
                for a,b in combinations(ms,2):
                    if a[0]==b[0] or a[2]==b[2]:continue
                    left=term(a[2]);right=term(b[2]);common=set(left)&set(right)
                    if len(common)!=1:continue
                    off=next(iter(common))
                    if not artifact(off) or off not in canonical or syn[off][3] or len(syn[off][1])!=1:continue
                    if left[off]&right[off]:continue
                    for la in sorted(left[off]):
                        for lb in sorted(right[off]):
                            if set(la.split())&set(lb.split()):continue
                            names=tuple(sorted((la,lb)));possible[off,names]=[a,b]
                if possible:counts['chains_with_dual_name']+=1
                for (off,names),witnesses in sorted(possible.items()):
                    parent=canonical[syn[off][1][0]];sense=canonical[off]
                    active=[m for m in ms if off in term(m[2])]
                    coloured=[m for m in active if m[3] is not None]
                    values=sorted({m[3] for m in coloured});ambiguous=any(len(term(n))>1 for n in names)
                    rec=dict(image=image,chain=ident,box=list(next(iter(boxes[ident]))),sense=sense,family=parent,
                        names=list(names),witness=[list(x) for x in witnesses],mentions=[list(x) for x in active],
                        colors=values,colour_captions=len({m[0] for m in coloured}),ambiguous_name=ambiguous)
                    by_pair[sense,parent,names].append(rec);observations.append(rec)
            if i%5000==0 or i==len(images):progress(i)
    summary=[]
    for (sense,parent,names),obs in sorted(by_pair.items()):
        images_seen={r['image'] for r in obs}
        coloured=defaultdict(set)
        for r in obs:
            if len(r['colors'])==1:coloured[r['image']].add(r['colors'][0])
        halves=[Counter(),Counter()];sizes=[0,0]
        for image,cs in coloured.items():
            j=int(digest(['flickr-image-half',image]),16)%2;sizes[j]+=1
            for c in cs:halves[j][c]+=1/len(cs)
        modes=[]
        for h in halves:
            top=h.most_common(2);modes.append(top[0][0] if top and (len(top)==1 or top[0][1]>top[1][1]) else None)
        reasons=[]
        if len(images_seen)<2:reasons.append('one grounded image')
        if sum(sizes)<8 or min(sizes)<3:reasons.append('colour reference coverage')
        if not modes[0] or modes[0]!=modes[1]:reasons.append('colour mode differs or undefined')
        old=[]
        if set(names)&prior_names or sense in prior_senses:old.append('earlier photo/CoDa identity or name')
        if parent in prior_parents:old.append('earlier discovery or reserved direct parent')
        summary.append(dict(case_id='flickr/'+sense+'/'+digest(names)[:12],sense=sense,family=parent,names=list(names),
            boxes=len(obs),images=len(images_seen),colour_images=len(coloured),split_images=sizes,split_mass=[dict(h) for h in halves],
            modes=modes,reference_eligible=not reasons,old=old,reference_reasons=reasons,
            two_colour_caption_boxes=sum(len(r['colors'])==1 and r['colour_captions']>=2 for r in obs),
            conflict_boxes=sum(len(r['colors'])>1 for r in obs),missing_colour_boxes=sum(not r['colors'] for r in obs),
            ambiguous=any(r['ambiguous_name'] for r in obs)))
    def eligible(which):
        bank=defaultdict(dict)
        for r in sorted(summary,key=lambda r:(-r['colour_images'],r['names'])):
            if which!='unfiltered' and not r['reference_eligible']:continue
            if which=='fresh' and r['old']:continue
            bank[r['family']].setdefault(r['sense'],r)
        pairs=[]
        for family,items in bank.items():
            for a,b in combinations(items.values(),2):
                if which!='unfiltered' and a['modes'][0]==b['modes'][0]:continue
                vs=[set(n.split()) for n in a['names']+b['names']]
                if any(x&y for x,y in combinations(vs,2)):continue
                pairs.append(dict(family=family,a=a['case_id'],b=b['case_id']))
        return dict(senses=sum(map(len,bank.values())),families=len(bank),at_least_two_senses=sum(len(v)>=2 for v in bank.values()),pairs=len(pairs),
                    paired_families=len({p['family'] for p in pairs})),pairs
    panels={};paired={}
    for w in ('unfiltered','references','fresh'):panels[w],paired[w]=eligible(w)
    write_lines(D/'case_results.jsonl',summary);write_lines(D/'groundings.jsonl',observations)
    save(D/'pairs.json',paired)
    report=dict(run=read(D/'registration.json')['id'],state='completed',images=len(images),counts=dict(counts),
        names=len(summary),senses=len({r['sense'] for r in summary}),observations=len(observations),panels=panels,
        distinct_alias_images=len({r['image'] for r in observations}),conflicting=sum(len(r['colors'])>1 for r in observations),
        unseen_missing='Six prior same-tokenizer runs without published questions in the earlier retrieval. No freshness claim without full audit.',
        gate=panels['fresh']['paired_families']>=34,new_forwards=0)
    save(D/'conclusion.json',report);print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
    else:raise ValueError('register or analyse')
