"""Audit four real names per contrast across flower species and labelled photographic concepts."""
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from fresh_flower_names import BIRDS, D as FLOWER, ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan
from fresh_bird_identity import WN, WN_SHA
from bird_part_measure import CUES
from within_class_colour import COLORS, SOURCE, normalized, taxonomy
from deploy.test_archive_client import runtime_identity

D=FLOWER.parent/'dual_name_identity_colour_v1'
ENTRY=Path(__file__).resolve()
METHOD='dual-names-sibling-colour-capacity.v1'
WHY='每个实物身份各用两个真实名称。在同一近类内找异色的另一身份，使四个名称组成可区分属科或词形猜测的对照。分别普查植物物种与照片物类。'
RULE=dict(
    sample='Flowers: previously archived 1074 species with an exact accepted binomial, USDA common name and corroborated typical flower colour. Use the source-chosen WordNet second name. Drop all previously prepared 72 species, their genera and all families in the 3172 sealed panel. Preserve older family exposure and previous source family split. Some names can remain ambiguous in ordinary English.',
    photos='Read each unique-sense Visual Genome colour annotation; one object divides unit mass among its recorded colours. Within each image average its object distributions before averaging over images of that sense. Keep the existing image-ID BLAKE2s 80/20 split. Each split must have >=8 distinct images; its top colour is unique with share >=.65 and a lead >=.20 and agrees across splits. Require exactly one immediate WordNet noun hypernym, no instance hypernym. Eligible words are English lowercase unique noun senses, different normalized names with no listed colour cue, attested as a surface label in >=2 images in this sense. Choose two such names by highest minimum number of named images, then smaller shared token set, then alphabetically. A multi-word name and an alternate spelling are identifiable issues; separately report disjoint words and note spelling-only proximity.',
    exposure='Filter all locally archived earlier prompt input names and sealed prompts in the prior exposure snapshot plus Phase 3172. For photos exclude if any WordNet alias was present as a whole phrase or the sense ID was prepared. Flag the corresponding source study, not claims about external pretraining. For plants include every recorded secondary option in this additional name check.',
    pairs='Within each original source split enumerate identical-parent, different-mode pairs where both have two distinct attested names. For plants report same genus and same botanical family separately. For photos use one direct hypernym, with whole parents assigned by seeded hash. Never pool botanical families and photo parents for passage. Count all pairs and distinct independent parent/families; also restrict both aliases to non-overlapping name words and both independent names across entities to a four-way distinction. At most one disjoint pair per independent family, prefer same genus in flowers then lexical disjointness then hash. Unpaired material remains accessible.',
    gate='Four-name contrast capacity requires >=12 distinct independent paired families per split in one domain with no repeated family across splits. Report more stringent same-genus and disjoint-word strata without substituting. A separate diagnostic of same-species alias stability can go forward in discovery if there are >=12 independently sampled families of dual-labelled entities with >=2 colours each supported by >=3 families, without claiming within-family identity. Confirm that diagnostic only with same material capacity in both splits plus predeclared discovery performance. Preserve training/test/source and split counts; no Qwen outputs opened. Data acquisition CPU <240 MiB disk. No test of a head or neuron in this run.')

def register(token):
    checked_dir(D,240*2**20,operation='冻结双名与近类异色材料')
    h=read(D/'history.json');assert all(not r['total'] for r in h['hits'][:2])
    assert file_sha(WN/'wordnet.zip')==WN_SHA
    source=h['parents'];files={k:v['files'] for k,v in source.items()}
    for k,v in source.items():
        for n,sha in v['files'].items():assert file_sha(ROOT/v['work']/n)==sha
    qs=[dict(case_id='flowers',source=source['flowers'],question='哪些剩余物种具有两个可用英文名，同科同属中是否有不同花色？'),
        dict(case_id='photos',source=source['photos'],question='哪些未测照片物类有两个被实物标注采用的英文名，且共享上位词的物类在两划分中颜色稳定而不同？')]
    write(D/'questions.jsonl',qs)
    orig=read(BIRDS/'protocol.json');sha=file_sha(ENTRY);qsha=file_sha(D/'questions.jsonl')
    p=orig|dict(title='同物双真名与近类异色：植物和照片词义的四名对照容量',objective=WHY,principle=RULE['pairs'],hypothesis='类别先验对同类异色的两个身份不能同时给出正确色词，而同物换名保持正确支持身份特异性。',alternatives=RULE['exposure'],criteria=RULE['gate'],entrypoint_sha256=sha,family_ids=['real-object-color','object-alias-four-way','plant-species-color'],
        dataset=dict(id='usda-flower-and-vg-double-vernacular',revision='1',case_count=2,content_sha256=qsha,split_manifest_sha256=digest(RULE),exposure=RULE['exposure']),
        acquisition=dict(model_id='USDA/WordNet/flower observations and VG photo annotations (CPU)',model_snapshot=digest(files),tokenizer_sha256=WN_SHA,inputs_sha256=qsha,code_sha256=sha,environment_sha256=digest(runtime_identity()),seed=3173,precision='integer annotation counts and float64 image means',generation=dict(model_forward=False),capture=dict(layers=['external annotation'],readouts=['fixed flower colour','photo object colour'],boundary='source colours, names, photo identity and original split')),
        analysis=dict(method_version=METHOD,code_sha256=sha,scoring_sha256=digest(RULE),selection=dict(rules=RULE,sources=files,history=file_sha(D/'history.json'),helpers={n:file_sha(ENTRY.with_name(n)) for n in ['within_class_colour.py','fresh_flower_names.py','bird_part_measure.py']}),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);client=Client(token_file=token);pf=client.preflight(p);save(D/'preflight.json',pf);save(D/'protocol.json',p)
    assert not any(x.get('suggestion')=='reuse_results' for x in pf['matches'])
    reg=client.start(pf,'dual-name-colour-'+digest(p)[:19],'new_acquisition',WHY,source['flowers']['run']);save(D/'registration.json',reg);print(reg['id'],flush=True)

def write(path,rows):
    with path.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')

def exposure(vocabulary):
    names={normalized(w) for w in vocabulary if w}
    sizes={len(w.split()) for w in names};found=set();ids=set()
    old=read(BIRDS/'exposure-files.json')
    paths={SOURCE.parent/k:v['q'] for k,v in old.items()}
    prior=read(FLOWER/'model/closeout.json');work=ROOT/prior['work'];paths[work]=read(FLOWER/'model/readback.json')['questions.jsonl']
    prompts=set()
    for folder,sha in paths.items():
        f=folder/'questions.jsonl';assert file_sha(f)==sha
        for line in f.open(encoding='utf8'):
            q=json.loads(line);ids.add(q.get('family_id'));ids.add(q.get('sense'));ids.add(q.get('taxon'))
            prompts.add(normalized(q.get('prompt','')))
            for k in ['noun','name','taxon']:
                if q.get(k):found.add(normalized(q[k]))
    for prompt in prompts:
        terms=prompt.split()
        for size in sizes:
            for j in range(len(terms)-size+1):
                phrase=' '.join(terms[j:j+size])
                if phrase in names:found.add(phrase)
    return found,ids,dict(files=len(paths),prompt_strings=len(prompts))

def photo_census():
    # Key by image first to avoid treating many annotations in one photo as independent.
    obs=defaultdict(dict); surfaces=defaultdict(lambda:defaultdict(set));counts=Counter();per_sense=Counter()
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as src:
        for r in csv.DictReader(src,delimiter='\t'):
            counts['instances']+=1;s=r['synsets']
            if not s or '|' in s:continue
            counts['unique_sense_instances']+=1;i=int(r['image_id']);per_sense[s]+=1
            if i not in obs[s]:obs[s][i]=[0.]*len(COLORS)
            cs=r['basic_colors'].split('|')
            for c in cs:obs[s][i][COLORS.index(c)]+=1/len(cs)
            for a in r['name'].split('|'):surfaces[s][normalized(a)].add(i)
    return obs,surfaces,counts,per_sense

def source_stats(images):
    totals=[[0.]*len(COLORS) for _ in range(2)];n=[0,0]
    for image,cs in images.items():
        split=int(int(hashlib.blake2s(str(image).encode()).hexdigest()[:8],16)%5==0)
        n[split]+=1;weight=sum(cs)
        for k,v in enumerate(cs):totals[split][k]+=v/weight
    splits=[]
    for ni,total in zip(n,totals):
        mass=[v/max(1,ni) for v in total];first,second=sorted(range(len(COLORS)),key=lambda k:-mass[k])[:2]
        splits.append(dict(images=ni,mass=mass,modal=COLORS[first],share=mass[first],lead=mass[first]-mass[second]))
    return splits

def clean(word):
    return bool(re.fullmatch("[a-z][a-z '-]+",word)) and not any(c in normalized(word).split() or (len(c)>=4 and c in normalized(word).replace(' ','')) for c in CUES)

def different(a,b):return set(normalized(a).split()).isdisjoint(normalized(b).split())

def prepare():
    p=read(D/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    print('开始核对名称、照片与来源划分',flush=True)
    idx,syn,can,_=taxonomy();word_offsets=defaultdict(set)
    for key,off in idx.items():word_offsets[key.rsplit('.n.',1)[0]].add(off)
    obs,surf,counts,per_sense=photo_census();plants=read(FLOWER/'species.json');prior=read(FLOWER/'panel.json')
    forbidden={v['taxon'] for li in prior.values() for v in li};genera={v['genus'] for li in prior.values() for v in li};lock_fams={v['family'] for v in prior['confirm']}
    photo_words={s:[w.replace('_',' ') for w in syn[idx[s]][0]] if s in idx else [] for s in obs}
    words=[a for ls in photo_words.values() for a in ls]+[a for v in plants for a in [v['name'],v['taxon'],*v['secondary_options']]]
    seen,senses,ex=exposure(words);records=[]
    for r in plants:
        n=r['taxon'];why=[];names=[r['name'],r['secondary']]
        if n in forbidden:why.append('previously prepared species')
        if r['genus'] in genera:why.append('previously prepared genus')
        if r['family'] in lock_fams:why.append('prior sealed family')
        if any(normalized(w) in seen for w in [r['name'],n,*r['secondary_options']]):why.append('name in old measured or reserved prompts')
        if not names[1]:why.append('no second accepted name')
        records.append(dict(case_id='flower/'+n,domain='flowers',entity=n,names=names,group=r['family'],parent=r['genus'],stage=r['stage'],expected=r['color'],refs=r['refs'],previous_family=r['previous_family'],reasons=why))
    for s in sorted(obs):
        off=idx.get(s);why=[];parents=syn[off][1] if off else [];group=can.get(parents[0],parents[0]) if len(parents)==1 else None
        if not off or not group or syn[off][3]:why.append('missing or nonunique immediate parent')
        allnames=photo_words[s]
        if s in senses or any(normalized(w) in seen for w in allnames):why.append('old prepared sense or synonym')
        options=sorted({w for w in allnames if clean(w) and len(word_offsets[w.replace(' ','_')])==1 and len(surf[s][normalized(w)])>=2})
        pairs=[(a,b) for a,b in combinations(options,2) if normalized(a)!=normalized(b)]
        names=min(pairs,key=lambda ab:(-min(len(surf[s][normalized(w)]) for w in ab),len(set(ab[0].split())&set(ab[1].split())),ab)) if pairs else []
        if not pairs:why.append('fewer than two unambiguous photo-attested names')
        stats=source_stats(obs[s]);tr,te=stats
        if min(tr['images'],te['images'])<8:why.append('fewer than eight images per split')
        if tr['modal']!=te['modal'] or min(tr['share'],te['share'])<.65 or min(tr['lead'],te['lead'])<.20:why.append('modal colour unstable')
        stage=('discovery' if int(digest(['dual-name-photo',group])[:8],16)%5<3 else 'confirm') if group else None
        records.append(dict(case_id='photo/'+s,domain='photos',entity=s,names=list(names),group=group,parent=group,stage=stage,expected=tr['modal'],instances=per_sense[s],splits=stats,photo_names={w:len(v) for w,v in surf[s].items() if v},reasons=why))
    summaries={};pair_list=[];panels={}
    for domain in ['flowers','photos']:
        buckets={};domain_rows=[r for r in records if r['domain']==domain]
        for stage in ['discovery','confirm']:
            good=[r for r in domain_rows if not r['reasons'] and r['stage']==stage];by=defaultdict(list);colors=defaultdict(set)
            for r in good:by[r['group']].append(r);colors[r['expected']].add(r['group'])
            candidates=[];paired=set();sibling=set();distinct=set();panel=[]
            for family,ls in sorted(by.items()):
                pairs=[]
                for a,b in combinations(sorted(ls,key=lambda r:r['entity']),2):
                    if a['expected']==b['expected'] or len({normalized(w) for r in (a,b) for w in r['names']})!=4:continue
                    dis=all(different(*r['names']) for r in (a,b));same=a['parent']==b['parent']
                    pair=dict(stage=stage,domain=domain,group=family,a=a['case_id'],b=b['case_id'],same_parent=same,disjoint_aliases=dis)
                    candidates.append(pair);pairs.append(pair);paired.add(family)
                    if same:sibling.add(family)
                    if dis:distinct.add(family)
                if pairs:panel.append(min(pairs,key=lambda x:(not x['same_parent'],not x['disjoint_aliases'],digest(x))))
            counts_by_colour={c:len(gs) for c,gs in colors.items()}
            buckets[stage]=dict(entities=len(good),groups=len(by),all_pairs=len(candidates),paired_groups=len(paired),same_parent_groups=len(sibling),disjoint_alias_groups=len(distinct),color_groups=counts_by_colour,diagnostic=len(by)>=12 and sum(v>=3 for v in counts_by_colour.values())>=2)
            pair_list.extend(candidates);panels[domain+'/'+stage]=panel
        summaries[domain]=dict(stages=buckets,paired_capacity=all(x['paired_groups']>=12 for x in buckets.values()),alias_capacity=all(x['diagnostic'] for x in buckets.values()),total=len(domain_rows),exclusion_counts=dict(Counter(w for r in domain_rows for w in r['reasons'])))
    write(D/'case_results.jsonl',records);write(D/'pairs.jsonl',pair_list);save(D/'panel.json',panels)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],state='completed',domains=summaries,photo_counts=dict(counts),previous=ex,model_forwards=0))
    print(summaries,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='measure':prepare()
