"""Draw a probability sample before measuring the model, retaining the complete sampling frame."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import gzip
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from flag_corner_material import read,rows,file_sha,save,digest,checked_dir,COLORS
from flower_species_pair import CUE
from sklearn.feature_extraction.text import TfidfVectorizer
from wordfreq import zipf_frequency

OUT=ROOT/'tests/gpt5/result/flower_name_coverage_v1'
BASE=OUT.parent/'flower_species_colour_v1'
REF=BASE/'analysis/flower-references.jsonl.gz'
USDA=BASE/'congeneric-alias-card'
RUNS=('run-30n_y8il','run-2pbqgnii','run-clei57xs','run-5pdupgy3')
SEED=3149
def rank(tag,name):return digest([SEED,tag,name])
def english(s):return ' '.join(re.findall('[a-z]+',s.casefold()))
def aliases():
    raw=USDA/'plantlst.txt';assert file_sha(raw)==read(USDA/'name-source.json')['sha256']
    mapping=defaultdict(list);inverse=defaultdict(set)
    with raw.open(encoding='cp1252',errors='replace',newline='') as src:
        for r in csv.DictReader(src):
            s=r['Scientific Name with Author'];a=r['Common Name'].strip()
            match=re.match(r'^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)',s)
            if not match or not a:continue
            n=match[1];inverse[english(a)].add(n)
            if '\ufffd' in s+a or r['Synonym Symbol'] or re.search(r'\b(?:var\.|ssp\.|subsp\.|forma\b)| ×| x ',s):continue
            mapping[n].append((a,r['Symbol'],s))
    colors=COLORS+['grey','scarlet','crimson','violet','lavender','ivory','gold','silver','azure','rosy']
    result={}
    for n,opts in mapping.items():
        if len(opts)!=1:continue
        a,code,s=opts[0];k=english(a)
        if len(inverse[k])==1 and re.fullmatch("[a-zA-Z][a-zA-Z '-]{1,65}",a) and not any(w.startswith(c) for w in k.split() for c in colors) and k!=english(n):
            result[n]=dict(text=a,code=code,entry=s,zipf=zipf_frequency(a,'en'))
    return result

def prepare():
    checked_dir(OUT,2*2**30,operation='冻结按物种抽样的完整分母')
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0 and h['reference']['sha256']==file_sha(REF)
    old=set();audit={}
    for rid in RUNS:
        w=OUT.parent/'routine-work'/rid;qs=rows(w/'questions.jsonl');rs=rows(w/'case_results.jsonl')
        old.update(q['noun'].split()[0] for q in qs)
        audit[rid]=dict(prepared=len(qs),prepared_species=len({q['noun'] for q in qs}),measured_outputs=sum(r.get('output') is not None for r in rs),question_sha=file_sha(w/'questions.jsonl'))
    with gzip.open(REF,'rt',encoding='utf8') as src:raw=[json.loads(line) for line in src]
    alias=aliases();eligible=[];donors=[];why=Counter();data=[];donor_gen=Counter()
    for n,g,split,refs,grade,c in raw:
        if not c:reason=grade
        elif g in old:reason='prior genus'
        elif not re.fullmatch(r'[A-Z][a-z]+ [a-z][a-z-]+',n):reason='irregular name'
        elif split=='train':reason='reference donor'
        else:reason='target'
        why[reason]+=1
        e=dict(name=n,genus=g,grade=grade,color=c,refs=refs,role=reason)
        if reason=='target':eligible.append(e)
        if reason=='reference donor':donors.append(e);donor_gen[g]+=1
        data.append(e)
    all_g=Counter(r['genus'] for r in data if r['color']);counts=Counter();cells=defaultdict(list)
    for r in eligible:
        g=r['genus'];name=r['name'];stage=('discovery','confirm')[int(rank('partition',g)[:8],16)%2]
        size='small' if all_g[g]<10 else 'large';cell='|'.join([stage,r['grade'],r['color'],size])
        r.update(stage=stage,cell=cell,size=size,lexical=bool(any(CUE.match(t.lower()) for t in name.split())),alias=alias.get(name),donors=donor_gen[g]);cells[cell].append(r)
    rep=[]
    for st in ('discovery','confirm'):
        for grade in ('corroborated','one source'):
            strata={k:grp for k,grp in cells.items() if grp[0]['stage']==st and grp[0]['grade']==grade}
            alloc={k:min(2,len(grp)) for k,grp in strata.items()}
            while sum(alloc.values())<96:
                k=max((k for k,v in strata.items() if alloc[k]<len(v)),key=lambda k:(len(strata[k])/(alloc[k]+1),k))
                alloc[k]+=1
            for k,grp in strata.items():
                take=alloc[k];ordered=sorted(grp,key=lambda r:rank('species',r['name']))
                for i,r in enumerate(ordered):
                    r.update(inclusion=take/len(grp),cell_n=len(grp),cell_draw=take,representative=i<take)
                    if i<take:rep.append(r|dict(panel='representative',pair=None))
    chosen={r['name'] for r in rep}
    challenge=[];pair_count={}
    for st in ('discovery','confirm'):
        by_g=defaultdict(list)
        for r in eligible:
            if r['stage']==st and r['name'] not in chosen and not r['lexical']:by_g[r['genus']].append(r)
        possible=[g for g,rs in by_g.items() if len({r['color'] for r in rs})>1]
        pair_count[st]=len(possible)
        for g in sorted(possible,key=lambda g:rank('pair genus',g))[:20]:
            rs=sorted(by_g[g],key=lambda r:rank('pair member',r['name']))
            left=rs[0];right=next(r for r in rs if r['color']!=left['color'])
            challenge.extend(r|dict(panel='contrast',pair=g) for r in (left,right))
    panel=rep+challenge
    donor_list=sorted(donors,key=lambda r:r['name']);gen=defaultdict(lambda:np.zeros(len(COLORS)))
    total=np.ones(len(COLORS));epithet=lambda r:r['name'].split()[1]
    for r in donor_list:
        j=COLORS.index(r['color']);gen[r['genus']][j]+=1;total[j]+=1
    prior=total/total.sum();vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),dtype=np.float32)
    x=vec.fit_transform([epithet(r) for r in donor_list]);donor_names=np.array([r['genus'] for r in donor_list])
    for r in panel:
        d=gen[r['genus']];p=(d+11*prior)/(d.sum()+11)
        sims=(x @ vec.transform([epithet(r)]).T).toarray().ravel();sims[donor_names==r['genus']]=-2
        top=np.argsort(-sims,kind='stable')[:11];hist=prior.copy()
        for j in top:hist[COLORS.index(donor_list[j]['color'])]+=1
        r['distribution']=dict(global_prior=prior.tolist(),genus=p.tolist(),spelling=(hist/hist.sum()).tolist());r['spelling_neighbours']=[donor_list[j]['name'] for j in top]
    sel={r['name']:(r['panel'],r['pair']) for r in panel}
    path=OUT/'frame.jsonl.gz'
    with path.open('wb') as rawfile,gzip.GzipFile(filename='',fileobj=rawfile,mode='wb',mtime=0) as f:
        for r in data:f.write((json.dumps(r|dict(chosen=sel.get(r['name'])),ensure_ascii=False,separators=(',',':'))+'\n').encode())
    material=dict(population=len(data),labelled=sum(bool(r['refs']) for r in data),roles=why,old_genera=sorted(old),old_runs=audit,reference_sha=file_sha(REF),usda_sha=file_sha(USDA/'plantlst.txt'),stage_counts=dict(Counter(r['stage'] for r in eligible)),pair_opportunities=pair_count,
                  cells={k:dict(n=len(g),take=g[0]['cell_draw']) for k,g in sorted(cells.items())},frame_sha=file_sha(path),panel_sha=digest(panel))
    save(OUT/'material.json',material);save(OUT/'panel.json',panel)
    assert len(sel)==len(panel) and len(rep)==384 and len(challenge)==80
    print('frozen frame',material['roles'],'stage targets',material['stage_counts'],'selected',len(panel),flush=True)
