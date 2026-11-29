"""Reuse photo-labelled objects and archived next-token responses under a same-parent identity swap."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from fruit_history_match import rows,exact_power
from real_object_color_material import COLORS,write_lines
from fruit_history_sources import read

OUT=ROOT/'tests/gpt5/result/within_class_color_v1'
SOURCE=OUT.parent/'routine-work/run-8gjenu06'
PHOTO=OUT.parent/'real_object_color_atlas_v1/object-photo-ee4eb14f9e484e1e0b6f50'
ENTRY=Path(__file__).resolve()
METHOD='vg-qwen-sister-identity-held-photos.v1'
FILES=['questions.jsonl','case_results.jsonl','protocol.json','native.npz','photo-instances.tsv.gz']
WN_SHA='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
RULE=dict(question='On archived, unaided Qwen3-14B English first predictions: within the same immediate noun hypernym, does the actual child noun improve prediction of held-out annotated photo colours compared to its matched sibling, a coarse class prior, and a name-form baseline? Distinguish distributions over eleven colours from unrestricted first token and complete free generation. No GPU or new causal intervention in this retrospective analysis.',
    sample='Take all former VG prompt senses with both original frames. Resolve sense ID to WordNet 3.0, require normalized prompt noun is an actual synset lemma, unique exact prompt name among measured senses, exactly one immediate ordinary @ hypernym, no explicit English basic colour stem incl grey, golden, silver, scarlet, crimson or violet. Exclude @i instance edges and ambiguous parentage. Preserve reasons. At least 20 different training photographs per sense. No model score or held photo colour can enter selection.',
    match='One disjoint pair per parent. Query object span token counts differ by at most one in EACH frame. Training image counts and (1+WordNet semantic-concordance tagged count for actual prompt lemma/sense) differ by no more than fourfold. These are familiarity proxies. Prefer primary pairs with different training-photo modal colours, each >=.45 mass, modal lead >=.10, both unique. Minimize sum absolute log support ratio and absolute log count+1 ratio, then total span length difference, then frozen hash. If none strict, retain best matched pair as broad diagnostic. Stratify parents by strict/broad, hash with fixed salt and alternate discovery and reserved groups. Freeze membership before reading model outputs or held colours; the original whole-corpus photo analysis was exposed. Old outputs do not become a new prospective lockbox.',
    forecasts='Photo holdout is original BLAKE2s image_id modulo 5 equals 0. One object gives unit mass split over annotated basic colours. Compare same-frame Qwen actual noun vs counterfactual other-noun answers, all training images pooled within parent, and name-form baseline (trigram Jaccard, five nearest other measured nouns excluding both paired senses and exact name duplicates, weighted by similarity; training distributions only, fallback to global). Also show actual child historical colour frequency (with 11 global pseudo-observations). Never substitute first colour-list argmax for the unrestricted top token. Ties fixed by published colour order.',
    gate='At least 24 strict parents per panel and >=5 held photos per member; incomplete pairs stay in records. Each original wording must satisfy on eligible strict discovery pairs: equally parent/child weighted gain in restricted top-colour hit vs each of sibling, parent and spelling >.05, 99% parent bootstrap and 99% image-cluster normal lower bounds >0 for all three. At least 60% of strict pairs produce both distinct training modal colour words as actual unrestricted first tokens in each wording. This screens readiness for actual independent original-world naming/circuit work. Keep strict and broad estimates and all losing examples. No capacity or discovery gate => withhold reserved question-level scores; all membership counts reported. Nominal 24-family exact directional sign-test power at p=.80 reported as orientation only, not power for the compound gate.',
    scope='Same WordNet parent groups object types or parts, not individual specimen IDs. Colour and photo distributions can vary with viewpoint, part, subtype and annotation. No hidden answers in model prompts; corpus pretraining overlap unknown. This audit cannot infer memory storage. Saved B26/H36 and selected B36/B39 activations are observed only. Full continuations and entire hidden field absent. Preserve source image IDs and object IDs, raw prompt and per-token provenance. No new images downloaded.')

def prepare(token):
    checked_dir(OUT,200*2**20,operation='冻结同类物品照片留出复核')
    evidence=read(OUT/'formal-search.json')
    assert evidence[0]['query']==['method',METHOD] and evidence[0]['count']==0 and file_sha(OUT/'wordnet.zip')==WN_SHA
    client=Client(token_file=token);parents={}
    for w,names in [(SOURCE,FILES),(PHOTO,['case_results.jsonl','protocol.json','conclusion.json'])]:
        rid=read(w/'conclusion.json')['run'];ack=client.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        objects={a['name']:a['sha256'] for a in ack['artifacts']}
        for n in names:assert objects[n]==file_sha(w/n)
        parents[rid]=dict(receipt=ack['receipt_sha256'],files={n:objects[n] for n in names})
    p=read(SOURCE/'protocol.json')
    with ZipFile(OUT/'wordnet.zip') as z:
        assert b'WordNet 3.0' in z.read('wordnet/README')
        (OUT/'wordnet-license.txt').write_bytes(z.read('wordnet/LICENSE'))
    rule=RULE|dict(input_hashes=parents,wordnet_sha=WN_SHA,wordnet_url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip',wordnet_docs='https://wordnet.princeton.edu/documentation/wndb5wn',search=file_sha(OUT/'formal-search.json'))
    plan=p|dict(title='无资料时物品身份是否胜过同类常见色：同一上位词配对与整张照片留出',objective=RULE['question'],principle=RULE['forecasts'],hypothesis='同一上位类别内细分物名，能在未参与配对的照片上增加颜色命中；仅凭类别、名称拼写或预估熟悉度不能解释全部增益。',alternatives='物类频率、词形线索、支持量或拍摄分布差异；模型只能在色词选项内区分。',criteria=RULE['gate'],entrypoint_sha256=file_sha(ENTRY),
        analysis=dict(method_version=METHOD,selection=rule,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);pf=client.preflight(plan);save(OUT/'preflight.json',pf)
    src=read(SOURCE/'conclusion.json')['run'];assert any(x['run_id']==src and x['suggestion']=='reuse_acquisition' for x in pf['matches'])
    rid='sibling-object-colour-'+digest(plan)[:20];save(OUT/'protocol.json',plan)
    save(OUT/'registration.json',client.start(pf,rid,'analysis_only','复用同题原答与全图像划分，首次在同一直接上位词、近似熟悉度和长度内交换物名预测，逐项检验是否超出物类常见色与拼写预测。',src))
    print('Registered',rid,'with verified parent objects',flush=True)

def normalized(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower().replace('_',' ')))
def taxonomy():
    idx={};syn={};tag=defaultdict(int)
    with ZipFile(OUT/'wordnet.zip') as z:
        for line in z.read('wordnet/index.noun').decode('ascii').splitlines():
            if not line or line.startswith(' '):continue
            a=line.split();word=a[0];n=int(a[2])
            for i,off in enumerate(a[-n:],1):idx[word+'.n.'+str(i).zfill(2)]=off
        for line in z.read('wordnet/data.noun').decode('ascii').splitlines():
            if not line or line.startswith(' '):continue
            prefix,gloss=line.split('|',1);a=prefix.split();n=int(a[3],16);names=a[4:4+2*n:2];j=4+2*n
            pointers=[a[j+1+4*i:j+5+4*i] for i in range(int(a[j]))]
            parents=[off for symbol,off,pos,st in pointers if symbol=='@' and pos=='n' and st=='0000']
            syn[a[0]]=(names,parents,gloss.strip(),any(s=='@i' for s,*_ in pointers))
        for line in z.read('wordnet/index.sense').decode('ascii').splitlines():
            sense,off,_,count=line.split()
            if '%1:' in sense:tag[off,normalized(sense.split('%')[0])]+=int(count)
    canonical={off:k for k,off in idx.items() if k.rsplit('.n.',1)[0]==syn[off][0][0].lower()}
    return idx,syn,canonical,tag

def observations(held):
    buckets={}
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as inp:
        for r in csv.DictReader(inp,delimiter='\t'):
            s=r['synsets']
            if not s or '|' in s:continue
            iid=int(r['image_id'])
            if iid not in buckets:buckets[iid]=int(hashlib.blake2s(str(iid).encode()).hexdigest()[:8],16)%5==0
            if buckets[iid]==held:yield iid,int(r['object_id']),s,r['basic_colors'].split('|')

def material(qs):
    idx,syn,canonical,tag=taxonomy();questions=defaultdict(list)
    for q in qs:
        if q['source']=='VG':questions[q['family_id']].append(q)
    names=Counter(normalized(q[0]['noun']) for q in questions.values());images=defaultdict(set);train=defaultdict(lambda:np.zeros(len(COLORS)))
    for iid,oid,s,labels in observations(False):
        images[s].add(iid)
        for col in labels:train[s][COLORS.index(col)]+=1/len(labels)
    base=sum(train.values());base/=base.sum()
    excluded={};available={};groups=defaultdict(list)
    for s,qq in questions.items():
        qq.sort(key=lambda x:x['frame']);assert len(qq)==2
        name=normalized(qq[0]['noun']);off=idx.get(s);why=None
        if not off:why='WordNet 3.0 sense missing'
        elif name not in {normalized(v) for v in syn[off][0]}:why='prompt not a lemma of this sense'
        elif names[name]!=1:why='same name used for multiple measured senses'
        elif any(v in name for v in [*COLORS,'grey','golden','silver','scarlet','crimson','violet']):why='overt colour string'
        elif len(syn[off][1])!=1 or syn[off][3]:why='no unique ordinary direct parent'
        elif len(images[s])<20:why='under 20 training photographs'
        if why:excluded[s]=why;continue
        parent=syn[off][1][0];dist=train[s]/train[s].sum();top=int(np.argmax(dist));best=sorted(dist,reverse=True)
        meta=dict(id=s,noun=qq[0]['noun'],parent=canonical[parent],parent_offset=parent,definition=syn[off][2],parent_definition=syn[parent][2],
            tag=tag[off,name],train_images=len(images[s]),train_objects=round(train[s].sum()),span_lengths=[len(q['span']) for q in qq],modal=COLORS[top],fraction=float(best[0]),lead=float(best[0]-best[1]),train_mass=train[s].tolist())
        available[s]=meta;groups[meta['parent']].append(s)
    pairs=[];unpaired={}
    for parent,members in sorted(groups.items()):
        options=[]
        for i,a in enumerate(sorted(members)):
            for b in sorted(members)[i+1:]:
                x,y=available[a],available[b];span=[abs(m-n) for m,n in zip(x['span_lengths'],y['span_lengths'])]
                exposure=abs(math.log(x['train_images']/y['train_images']));tagdif=abs(math.log((1+x['tag'])/(1+y['tag'])))
                if max(span)>1 or max(exposure,tagdif)>math.log(4)+1e-12:continue
                strict=x['modal']!=y['modal'] and min(x['fraction'],y['fraction'])>=.45 and min(x['lead'],y['lead'])>=.1
                options.append((not strict,exposure+tagdif,sum(span),digest([parent,a,b]),a,b))
        if not options:
            unpaired[parent]=dict(reason='one eligible child' if len(members)==1 else 'no pair within support/tag/span calipers',members=members);continue
        broad,_,_,_,a,b=min(options)
        pairs.append(dict(parent=parent,a=a,b=b,strict=not broad))
    for strict in (False,True):
        bucket=sorted((p for p in pairs if p['strict']==strict),key=lambda p:digest(['vg3147',p['parent']]))
        for i,p in enumerate(bucket):p['stage']='discovery' if i%2==0 else 'reserve'
    return dict(questions=len(qs),senses=len(questions),exclusions=excluded,available=available,unpaired=unpaired,pairs=pairs,train_images=len(set.union(*images.values())),power=exact_power(24)),train,base

def gram(s):
    val=' '+normalized(s)+' ';return {val[i:i+3] for i in range(len(val)-2)}
def distribution(mass,base):return (mass+11*base)/(mass.sum()+11)
def prepare_predictions(panel,material,rr,train,base):
    available=material['available'];known={k:gram(v['noun']) for k,v in available.items()}
    pred={};public={}
    for pair in panel:
        a,b=pair['a'],pair['b'];parent=pair['parent']
        group=[s for s,v in available.items() if v['parent']==parent];coarse=distribution(sum((train[s] for s in group)),base)
        for own,other in [(a,b),(b,a)]:
            qgram=known[own];scores=[(len(qgram&g)/max(1,len(qgram|g)),s) for s,g in known.items() if s not in (own,other) and available[s]['noun'] not in (available[own]['noun'],available[other]['noun'])]
            neighbors=sorted(((score,k) for score,k in scores if score>0),key=lambda z:(-z[0],z[1]))[:5]
            shape=sum((score*distribution(train[k],base) for score,k in neighbors),np.zeros(11))
            lex=shape/shape.sum() if shape.sum()>0 else base.copy()
            for f in (0,1):
                def native(s):
                    record=rr[s,f];x=np.array(record['scores']);p=np.exp(x-x.max());return p/p.sum()
                out=rr[own,f]['output'].strip().lower().replace('grey','gray')
                P=dict(own=native(own),sister=native(other),parent=coarse,spelling=lex,photo_identity=distribution(train[own],base))
                pred[own,f]={k:int(np.argmax(v)) for k,v in P.items()}|dict(unrestricted=COLORS.index(out) if out in COLORS else -1)
                public[own,f]=dict(pred={k:(COLORS[v] if v>=0 else None) for k,v in pred[own,f].items()},probabilities={k:v.tolist() for k,v in P.items()},neighbors=neighbors,raw_token=rr[own,f]['output'],raw_id=rr[own,f]['top'],partner=other)
    return pred,public

KEYS=('own','sister','parent','spelling','photo_identity','unrestricted')
def evaluate(panel,mat,rr,train,base,by_obs,stage):
    pred,pub=prepare_predictions(panel,mat,rr,train,base);info={};cases=[]
    for f in (0,1):
        bypair={}
        for pair in panel:
            left,right=pair['a'],pair['b'];cluster=defaultdict(lambda:np.zeros(len(KEYS)));children=[];eligible=True
            for s in (left,right):
                observed=by_obs.get(s,[]);n=len(observed);hist=np.zeros(11);metrics=np.zeros(len(KEYS));images={iid for iid,_,_ in observed}
                if len(images)<5:eligible=False
                for iid,oid,labels in observed:
                    mass=np.zeros(11);mass[labels]=1/len(labels);hist+=mass
                    scores=np.array([mass[idx] if idx>=0 else 0. for idx in (pred[s,f][k] for k in KEYS)])
                    metrics+=scores
                    # elementwise numerator minus ratio-times-weight computed later
                    cluster[iid]+=scores/(2*n)
                children.append(metrics/max(1,n))
                cases.append(dict(case_id=rr[s,f]['case_id'],id=s,parent=pair['parent'],stage=stage,strict=pair['strict'],frame=f,photo_images=len(images),photo_objects=n,photo_mass=hist.tolist(),
                    hit={k:float(v) for k,v in zip(KEYS,children[-1])},**pub[s,f]))
            weights=Counter()
            for s in (left,right):
                for iid,_,_ in by_obs.get(s,[]):weights[iid]+=1/(2*len(by_obs[s]))
            correct=all(pub[s,f]['pred']['unrestricted']==mat['available'][s]['modal'] for s in (left,right))
            bypair[pair['parent']]=(np.mean(children,axis=0),cluster,weights,pair['strict'],correct,eligible)
        for kind in ('all','strict'):
            selected=[v for v in bypair.values() if v[5] and (kind=='all' or v[3])];n=len(selected)
            if not n:info[str(f)+'/'+kind]=dict(pairs=0,passed=False);continue
            vals=np.array([v[0] for v in selected]);means=vals.mean(0);rng=np.random.default_rng(314710+f);draw=rng.integers(n,size=(12000,n));contrasts={}
            image_influence=defaultdict(lambda:np.zeros(len(KEYS)))
            for _,cluster,weights,*_ in selected:
                for iid,v in cluster.items():image_influence[iid]+=v-means*weights[iid]
            inf=np.stack(list(image_influence.values()));assert np.max(np.abs(inf.sum(0)))<1e-5
            for i,k in enumerate(KEYS[1:4],1):
                gain=float(means[0]-means[i]);boot=(vals[:,0]-vals[:,i])[draw].mean(1)
                lo,hi=np.quantile(boot,[.005,.995]).tolist();se=np.linalg.norm(inf[:,0]-inf[:,i])/n*np.sqrt(len(inf)/max(1,len(inf)-1));ci=[gain-2.576*se,gain+2.576*se]
                contrasts[k]=dict(gain=gain,parent_ci99=[lo,hi],image_ci99=ci,passed=bool(gain>.05 and min(lo,ci[0])>0))
            both=sum(v[4] for v in selected)
            info[str(f)+'/'+kind]=dict(pairs=n,both_native=both,photo_images=len(inf),hit=dict(zip(KEYS,means.tolist())),contrasts=contrasts,
                passed=bool(kind=='strict' and n>=24 and both>=.6*n and all(c['passed'] for c in contrasts.values())))
    return info,cases

def analyze():
    plan=read(OUT/'protocol.json');assert file_sha(ENTRY)==plan['entrypoint_sha256'] and file_sha(OUT/'wordnet.zip')==WN_SHA and read(OUT/'registration.json')['state']=='running'
    for n,h in plan['analysis']['selection']['input_hashes'][read(SOURCE/'conclusion.json')['run']]['files'].items():assert file_sha(SOURCE/n)==h
    qs=rows(SOURCE/'questions.jsonl');mat,train,base=material(qs)
    save(OUT/'matching-before-outcomes.json',mat);print('Frozen matching',len(mat['pairs']),file_sha(OUT/'matching-before-outcomes.json'),flush=True)
    rr={};by_obs=defaultdict(list);allcases=[];summary={};eligible_ids=set()
    for stage in ('discovery','reserve'):
        panel=[p for p in mat['pairs'] if p['stage']==stage]
        if stage=='reserve' and not all(summary['discovery'][str(f)+'/strict']['passed'] for f in (0,1)):
            summary['reserve_missing']='Discovery did not clear frozen strict sample, gain and unrestricted first-token criteria.';break
        selected={p[k] for p in panel for k in ('a','b')};eligible_ids.update(selected)
        for line in (SOURCE/'case_results.jsonl').open(encoding='utf8'):
            row=json.loads(line)
            if row['source']=='VG' and row['family_id'] in selected:rr[row['family_id'],row['frame']]=row
        for iid,oid,s,labels in observations(True):
            if s in selected:by_obs[s].append((iid,oid,[COLORS.index(v) for v in labels]))
        summary[stage],cases=evaluate(panel,mat,rr,train,base,by_obs,stage);allcases.extend(cases)
        print('Evaluated',stage,len(cases),flush=True)
    used={r['case_id']:r for r in allcases};pair_lookup={p[k]:p for p in mat['pairs'] for k in ('a','b')};out=[]
    for q in qs:
        key=q['case_id'];s=q['family_id'];row=used.get(key)
        if not row:
            cause='Not a photograph-derived item' if q['source']!='VG' else mat['exclusions'].get(s,'')
            if not cause:cause='Reserved under frozen gate' if s in pair_lookup else 'No selected matched sibling under frozen rule'
            row=dict(case_id=key,id=s,missing=cause)
        out.append(row)
    write_lines(OUT/'case_results.jsonl',out)
    with gzip.open(OUT/'held-image-evidence.tsv.gz','wt',encoding='utf8',newline='') as outp:
        outp.write('synset\timage_id\tobject_id\tcolours\n')
        for s,obs in sorted(by_obs.items()):
            for iid,oid,labels in obs:outp.write(f"{s}\t{iid}\t{oid}\t"+'|'.join(COLORS[x] for x in labels)+'\n')
    shutil.copyfile(SOURCE/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(ENTRY,OUT/'test.py')
    save(OUT/'conclusion.json',dict(run=read(OUT/'registration.json')['id'],parent=read(SOURCE/'conclusion.json')['run'],state='completed',history=mat['questions'],analyzed=len(allcases),images=len({iid for observations_ in by_obs.values() for iid,_,_ in observations_}),objects=sum(len(o) for o in by_obs.values()),matched={st:{k:sum(p['stage']==st and (k=='all' or p['strict']) for p in mat['pairs']) for k in ('all','strict')} for st in ('discovery','reserve')},panels=summary,missing_full_generation='Original endpoint captured only the unrestricted next token, not a continuation ending in EOS.',missing_causal='No new intervention in a within-parent contrast. Existing selected coordinates are observational.'))

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='analyze':analyze()
