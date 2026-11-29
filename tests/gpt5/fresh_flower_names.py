"""Select unprompted common names of real plants from independently recorded flower colours."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import csv,gzip,json,re,sys,shutil
from urllib.parse import urlencode
from fresh_bird_identity import D as BIRDS,ROOT,checked_dir,file_sha,read,save,digest,validate_plan,Client,WN,WN_SHA
from flower_population_panel import USDA,english,aliases
from within_class_colour import taxonomy
from bird_part_measure import CUES

D=BIRDS.parent/'fresh_flower_names_v1';TRIPLE=D.parent/'flower_three_colour_capacity_v1';ENTRY=Path(__file__).resolve()
METHOD='fresh-common-flower-alias-contrast.v1';GPU='qwen-fresh-common-flower-contrast.v1'
WHY='首次在剩余跨来源一致的真实物种中按整科隔离，用可消歧的英文俗名比较同属异色和异属同色，并单列同一物种的第二个英文别名能否保持选色。'
RULE=dict(question=WHY,scope='Reuse exhaustive externally corroborated material. Require original triple-capacity eligibility (previous prepared/reserved genera, epithets, Latin cues, USDA ambiguity etc.), additionally exclude all genera used in that study’s selected triples, actual previous common/scientific names and their tracked aliases. Retain only uniquely joined USDA accepted species with a unique nationwide English common name and family. If a WordNet 3.0 synset contains this exact scientific binomial, collect further English lemmas; secondary alias must point to only one noun sense and be unique across species. Exclude all aliases with known colour morphemes, duplicate or non-English forms. Any prior measured synonym excludes the whole species. English vernaculars can remain ambiguous outside these sources. Cross-database agreement does not establish independent specimens.',
    groups='Split entire USDA botanical families, not names, by fixed digest mod 5 <3 discovery, otherwise confirmation. Within each genus take at most one real discordant pair. Prefer pairs whose cleaned national common names share the last word (never required), then different WordNet aliases available, then deterministic hash. For the GPU panel choose one pair per botanical family first, up to 12 pairs; add up to one singleton per previously unrepresented family, minority colours chosen first, total <=36 species per stage. Outside-family same-colour matches counted. Report both conditionalpair and broad gauges; keep sibling cases separate from singletons. Scientific names and outcomes not present in prompts.',
    gate='Natural diagnostic requires >=8 distinct discovery families, >=2 hues each in >=2 families. Confirmatory species-identity contrast needs >=12 different families with discordant pairs in each stage. A secondary alias comparison requires both aliases recorded for the same species. Do not create a second alias by editing the words. Forecast behaviours in two separately frozen phrasings; score real full-vocabulary free generation and recorded photo/flora evidence independently. No exposure claim concerning pretraining.')

def find_register(token):
    checked_dir(D,160*2**20,operation='新俗名与同属异色花的物种容量')
    cl=Client(token_file=token);hits=[]
    for k,q in [('method',METHOD),('method',GPU),('q','同属'),('q','俗名'),('q','花色'),('q','别名')]:
        res=cl.request('/runs?'+urlencode({k:q,'limit':30}));hits.append(dict(key=k,term=q,total=res['total'],items=[{j:x.get(j) for j in ('id','title','reason')} for x in res['items']]))
    assert hits[0]['total']==hits[1]['total']==0
    pr=read(TRIPLE/'closeout.json');rr=cl.request('/runs/'+pr['run']+'/receipt?verify=true');assert rr['readback_verified'] and rr['receipt_sha256']==pr['receipt']
    source={a['name']:a['sha256'] for a in rr['artifacts']};assert all(file_sha(TRIPLE/n)==source[n] for n in ['questions.jsonl.gz','case_results.jsonl.gz','panel.json','protocol.json'])
    assert file_sha(USDA/'plantlst.txt')==read(USDA/'name-source.json')['sha256'] and file_sha(WN/'wordnet.zip')==WN_SHA
    save(D/'history.json',dict(hits=hits,source=pr,files=source,usda=read(USDA/'name-source.json'),prior_bird=read(BIRDS/'conclusion.json')['run']))
    code=file_sha(ENTRY);p=read(TRIPLE/'protocol.json')|dict(title='同属异色花的新英文俗名与第二种英文别名：按科隔离的材料审计',objective=WHY,principle=RULE['scope'],hypothesis=RULE['groups'],alternatives=RULE['scope'],criteria=RULE['gate'],entrypoint_sha256=code,
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=RULE|dict(hashes=source,usda=file_sha(USDA/'plantlst.txt'),wordnet=WN_SHA,exposure_files=file_sha(BIRDS/'exposure-files.json'),helpers={s:file_sha(ENTRY.with_name(s)) for s in ('flower_population_panel.py','within_class_colour.py','fresh_bird_identity.py')}),required_artifact_roles=['questions','results','case_results','evidence']))
    validate_plan(p);fp=cl.preflight(p);save(D/'preflight.json',fp);save(D/'protocol.json',p)
    assert any(i['run_id']==pr['run'] and i['suggestion']=='reuse_acquisition' for i in fp['matches'])
    reg=cl.start(fp,'fresh-plant-names-'+digest(p)[:19],'analysis_only',WHY,pr['run']);save(D/'registration.json',reg);print(reg['id'],flush=True)

def panel_species():
    from flower_cross_statistics import has_cue
    p=read(D/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and read(D/'registration.json')['state']=='running'
    from fresh_bird_identity import ROOT
    oldfile=read(BIRDS/'exposure-files.json')
    assert file_sha(BIRDS/'exposure-files.json')==p['analysis']['selection']['exposure_files']
    oldtexts=set();oldsenses=set();old_plant_labels=set()
    for folder,v in oldfile.items():
        w=BIRDS.parent/'routine-work'/folder
        assert file_sha(w/'questions.jsonl')==v['q'] and file_sha(w/'case_results.jsonl')==v['a']
        ids={r['case_id'] for line in (w/'case_results.jsonl').read_text(encoding='utf8').splitlines() for r in [json.loads(line)] if isinstance(r.get('output'),str)}
        for line in (w/'questions.jsonl').read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            if r['case_id'] in ids:
                if r.get('prompt'):oldtexts.add(' '+english(r['prompt'])+' ')
                for field in ('noun','taxon','species','latin','scientific','name','entity'):
                    if isinstance(r.get(field),str):old_plant_labels.add(english(r[field]))
                if folder in ('run-8gjenu06','run-atdtix1h'):oldsenses.add(r.get('family_id',''))
    idx,syn,_,_=taxonomy();oldaliases={english(name.replace('_',' ')) for sid in oldsenses if sid in idx for name in syn[idx[sid]][0]}
    words=defaultdict(set)
    for key,off in idx.items():words[key.rsplit('.n.',1)[0]].add(off)
    us=aliases();family={};previous_families=set();latin_names=set()
    with (USDA/'plantlst.txt').open(encoding='cp1252',errors='replace',newline='') as f:
        for r in csv.DictReader(f):
            name=re.match(r'^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)',r['Scientific Name with Author'])
            if name:
                latin_names.add(english(name[1]))
                if english(name[1]) in old_plant_labels or english(r['Common Name']) in old_plant_labels:previous_families.add(r['Family'].strip())
            if not r['Synonym Symbol']:family[r['Symbol']]=r['Family'].strip()
    triple=read(TRIPLE/'panel.json')
    blocked={r['genus'] for r in triple} if isinstance(triple,list) else {r['genus'] for r in triple['selected']}
    excluded=Counter();ss=[];dictionary_cues=set(CUES)|{'lavender','crimson','blood','butter','snow','milk','flame','ruby','carmine','lemon','sulfur','sulphur'}
    def clean(a):
        return bool(re.fullmatch("[a-zA-Z][a-zA-Z' -]{1,65}",a)) and not any(c in english(a).replace(' ','') for c in dictionary_cues if len(c)>=4) and not any(t in dictionary_cues for t in english(a).split())
    for line in gzip.open(TRIPLE/'case_results.jsonl.gz','rt',encoding='utf8'):
        n,reason,refs=json.loads(line)
        if reason!='eligible':excluded[reason]+=1;continue
        g=n.split()[0]
        if g in blocked:excluded['reserved triple genus']+=1;continue
        if n not in us or not family.get(us[n]['code']):excluded['no unique national common name and family']+=1;continue
        alias=us[n]['text'];key=n.lower().replace(' ','_');offs=words.get(key,set());allterms=set()
        if len(offs)==1:allterms={v.replace('_',' ') for v in syn[next(iter(offs))][0]}
        terms={n,alias}|allterms
        if not clean(alias):excluded['vernacular colour or form cue']+=1;continue
        if any(english(t) in oldaliases or any(' '+english(t)+' ' in txt for txt in oldtexts) for t in terms):
            excluded['known previous prompt name or synonym']+=1;continue
        color=set(v for v in refs.values() if v);assert len(color)==1 and sum(bool(v) for v in refs.values())>=2
        sec=sorted(t for t in allterms if t[0].islower() and english(t) not in latin_names and english(t) not in (english(n),english(alias)) and clean(t) and len(words[t.lower().replace(' ','_')])==1 and not t.lower().startswith(g.lower()+' '))
        fam=family[us[n]['code']]
        ss.append(dict(taxon=n,genus=g,family=fam,previous_family=fam in previous_families,name=alias,secondary_options=sec,refs=refs,color=color.pop(),usda=us[n]['code'],wn_offset=next(iter(offs)) if len(offs)==1 else None))
    counts=Counter(english(s) for b in ss for s in [b['name']]+b['secondary_options'])
    for b in ss:
        b['secondary']=next((s for s in b['secondary_options'] if counts[english(s)]==1),None)
        b['stage']='discovery' if int(digest(['alias-family-3171',b['family']])[:8],16)%5<3 else 'confirm'
    panel={};groups={}
    for stage in ('discovery','confirm'):
        items=[b for b in ss if b['stage']==stage];by=defaultdict(list)
        for it in items:by[it['genus']].append(it)
        per_family=defaultdict(list);all_pairs=0
        def rank(a,b):return (-int(english(a['name']).split()[-1]==english(b['name']).split()[-1]),-int(bool(a['secondary']))-int(bool(b['secondary'])),digest([a['taxon'],b['taxon']]))
        for gen,li in sorted(by.items()):
            candidates=[(rank(a,b),a,b) for a,b in combinations(li,2) if a['color']!=b['color'] and a['family']==b['family']]
            all_pairs+=len(candidates)
            if candidates:
                choice=min(candidates,key=lambda r:r[0]);per_family[choice[1]['family']].append(choice)
        pairs=[min(v,key=lambda r:r[0]) for _,v in sorted(per_family.items())]
        pairs=sorted(pairs,key=lambda v:v[0]);selected=[]
        for _,a,b in pairs[:12]:
            selected.extend([a|dict(peer=b['taxon']),b|dict(peer=a['taxon'])])
        taken={r['family'] for r in selected};freq=Counter(r['color'] for r in items)
        for it in sorted(items,key=lambda x:(freq[x['color']],-int(bool(x['secondary'])),digest([x['taxon']]))):
            if len(selected)>=36:break
            if it['family'] not in taken:selected.append(it|dict(peer=None));taken.add(it['family'])
        panel[stage]=selected
        groups[stage]=dict(n=len(items),families=len({r['family'] for r in items}),genera=len(by),sibling_pairs=all_pairs,pair_families=len(pairs),same_colour_cross_family=sum(a['family']!=b['family'] and a['color']==b['color'] for a,b in combinations(items,2)),second_alias=sum(bool(b['secondary']) for b in items),selected=len(selected),selected_families=len(taken),colours=dict(Counter(r['color'] for r in selected)))
    assert not {r['family'] for r in panel['discovery']}&{r['family'] for r in panel['confirm']}
    c=defaultdict(set)
    for r in panel['discovery']:c[r['color']].add(r['family'])
    save(D/'panel.json',panel);save(D/'species.json',ss);save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],parent=read(TRIPLE/'closeout.json')['run'],groups=groups,exclusions=dict(excluded),total=sum(excluded.values())+len(ss),qualified=len(ss),descriptive=groups['discovery']['selected_families']>=8 and sum(len(v)>=2 for v in c.values())>=2,pair_capacity=all(v['pair_families']>=12 for v in groups.values())))
    assert len(ss)+sum(excluded.values())==269720
    print(groups,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':find_register(sys.argv[2])
    else:panel_species()
