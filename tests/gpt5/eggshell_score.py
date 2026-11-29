"""Score frozen species identities and keep optical measurements distinct from colour names."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import re
import sys
import zipfile
import numpy as np
from eggshell_source_audit import OUT, ROOT, RULE, figure, file_sha, key, normalized, read, rows, save, write_lines

HUES={'blue','brown','white'}
CUES=re.compile(r'\b(red|rufous|brown|black|white|blue|bluegreen|green|yellow|grey|gray|pink|purple|orange|violet|scarlet|crimson|golden|silver|pale|dark|azure|chestnut|buff|tawny|bronze|slate|ashy|saffron)\b',re.I)
LATIN=('albus','alba','album','albifrons','alba','niger','nigra','ater','atra','rufus','rufa','rubra','rubens','viridis','caeruleus','caerulea','flavus','flava','purpurea','cinerea')

def read_spectra():
    pkg=ROOT/'tests/gpt5_temp/eggshell_reader'
    if pkg.exists():sys.path.insert(0,str(pkg))
    import pyreadr
    with zipfile.ZipFile(OUT/'spectra.zip') as z:
        raw=z.read('reflectance_data.RData')
    temp=OUT/'local-reflectance.RData'
    temp.write_bytes(raw)
    obs=pyreadr.read_r(str(temp),use_objects=['avg_species'])['avg_species']
    assert list(obs.columns)==['wl',*['sp'+str(i) for i in range(1,637)]]
    wl=obs['wl'].to_numpy().astype(float)
    assert (np.diff(wl)>0).all() and wl[0]<=400 and wl[-1]>=700
    return wl,obs

def lab(wl,reflect):
    cmf=np.loadtxt(OUT/'CIE_xyz_1931_2deg.csv',delimiter=',')
    illum=np.loadtxt(OUT/'CIE_std_illum_D50.csv',delimiter=',')
    grid=np.arange(400,701)
    weights=np.column_stack([np.interp(grid,cmf[:,0],cmf[:,j]) for j in (1,2,3)])*np.interp(grid,illum[:,0],illum[:,1])[:,None]
    ratios=np.interp(grid,wl,reflect)@weights/(100*weights.sum(axis=0))
    d=6/29
    f=np.where(ratios>d**3,np.cbrt(ratios),ratios/(3*d*d)+4/29)
    return [float(116*f[1]-16),float(500*(f[0]-f[1])),float(200*(f[1]-f[2]))]

def score_proxy(items):
    usable=[r for r in items if r['book'] in HUES and r['peak'] and r['family']]
    train=[r for r in usable if r['fold']=='discovery'];held=[r for r in usable if r['fold']=='held']
    def prob(rs):return (1+sum(r['book']=='blue' for r in rs))/(2+len(rs))
    byband={p:prob([r for r in train if r['peak']==p]) for p in ('long','medium')}
    g=prob(train);other=[r for r in items if r['peak'] and r['family']]
    vals=[]
    for r in held:
        f=[x for x in other if x['family']==r['family'] and x['name']!=r['name']]
        gen=[x for x in f if x['name'].split()[0]==r['name'].split()[0]]
        peers=gen or f
        pred=byband[r['peak']]; y=float(r['book']=='blue')
        close=float(np.mean([byband[x['peak']] for x in peers])) if peers else None
        vals.append(dict(name=r['name'],family=r['family'],book=r['book'],peak=r['peak'],target=int(y),pred=pred,global_prior=g,near=close,rank=('genus' if gen else 'family') if peers else None,
            more_than_global=(g-y)**2-(pred-y)**2,more_than_near=None if close is None else (close-y)**2-(pred-y)**2))
    rng=np.random.default_rng(3228)
    def summarize(data,k):
        by=defaultdict(list)
        for v in data:
            if v[k] is not None:by[v['family']].append(v[k])
        if not by:return dict(n=0,families=0,mean=None,ci=None)
        a=np.array([np.mean(by[f]) for f in sorted(by)])
        lo,hi=np.quantile(rng.choice(a,(5000,len(a))).mean(axis=1),[.025,.975])
        return dict(n=sum(map(len,by.values())),families=len(by),mean=float(a.mean()),ci=[float(lo),float(hi)])
    match=[v for v in vals if v['near'] is not None]
    metrics={s:summarize(dat,k) for s,dat,k in [('global_all',vals,'more_than_global'),('global_matched',match,'more_than_global'),('near_matched',match,'more_than_near'),('genus_only',[v for v in match if v['rank']=='genus'],'more_than_near')]}
    good=all(metrics[k]['families']>=24 and metrics[k]['ci'][0]>0 for k in ('global_matched','near_matched'))
    return dict(train=len(train),held=len(held),train_families=len({r['family'] for r in train}),held_families=len({r['family'] for r in held}),parameters=byband,global_prior=g,metrics=metrics,passed=good,rows=vals)

def pairs(items,rank):
    grouped=defaultdict(list)
    for r in items:
        if r['book'] in HUES and r['family']:grouped[r['family']].append(r)
    found=[]
    for fam,ls in sorted(grouped.items()):
        for a,b in combinations(sorted(ls,key=lambda x:x['name']),2):
            if a['book']==b['book'] or (rank=='genus' and a['name'].split()[0]!=b['name'].split()[0]):continue
            found.append([fam,a['name'],b['name']]);break
    return found

def analyse():
    p=read(OUT/'protocol.json');assert read(OUT/'registration.json')['id']
    for n,h in p['analysis']['selection']['deps'].items():assert file_sha(Path(__file__).with_name(n))==h
    meta=read(OUT/'source-files.json')
    for n in ['book.csv','spectra.zip','taxonomy.csv','plos-phylogeny.pdf']:assert file_sha(OUT/n)==meta[n]['sha256']
    inputs=[json.loads(s) for s in (OUT/'questions.jsonl').read_text('utf8').splitlines()]
    assert file_sha(OUT/'questions.jsonl')==p['dataset']['content_sha256']
    book=defaultdict(list)
    for r in rows('book.csv',';'):book[normalized(r['Species'])].append(r['Egg_colour'].strip().lower())
    figs=figure(True);ids=key();wl,obs=read_spectra()
    save(OUT/'wavelengths.json',wl.tolist())
    items=[]
    for q in inputs:
        n=q['name'];sp=q['source_id'];src=figs.get(n,{});label=book.get(n,[])
        raw=obs[sp].to_numpy().astype(float) if sp else None
        if raw is not None and (not np.isfinite(raw).all() or not (raw>=0).all()):raise ValueError('Invalid spectrum '+sp)
        named=bool(sp and sp in ids); eng=q['english'] or ''
        flags=[]
        if not eng:flags.append('通行名和当前分类未精确核实')
        if sp and not named:flags.append('原谱仅有编号，未核实物种')
        if not sp:flags.append('无已实名核合的种均底色反射谱')
        if label:flags.append('书表分三色，缺逐种斑点字段和避斑读色说明')
        if sp:flags.append('种均谱缺逐标本、窝号和采集年份')
        hint=bool(CUES.search(eng) or any(w in LATIN for w in n.lower().split()))
        if hint:flags.append('用名含可能提示色彩的词素')
        if q['prior_cub_identity']:flags.append('既有羽区资料中有同学名，蛋色前向未核实')
        items.append(q|dict(book=label[0] if len(set(label))==1 and label[0] in HUES else None,book_values=label,source_key_verified=named,
            peak=src.get('peak'),figure_colour=src.get('vector_colour'),spectrum=raw.tolist() if raw is not None else None,
            lab400_700=lab(wl,raw) if raw is not None else None,colour_name_cue=hint,flags=flags,
            model=dict(measured=False,answer=None,token=None,raw=None,reason='独立物对未达机制门，本轮为外部实物观测。')))
    proxy=score_proxy(items)
    save(OUT/'proxy.json',proxy)
    for v in proxy['rows']:
        next(r for r in items if r['name']==v['name'])['held_prediction']=v
    linked=[r for r in items if r['source_key_verified'] and r['book']]
    upper={k:pairs(linked,k) for k in ('genus','family')}
    assert len(upper['family'])<24, 'Additional eligibility review required; do not declare closed'
    sourcebook=[r for r in items if r['book']]
    numeric=dict(book_lines=sum(map(len,book.values())),book_unique=len(book),book_named=len(sourcebook),counts=dict(Counter(r['book'] for r in sourcebook)),
        taxonomy_matched=sum(bool(r['family']) for r in sourcebook),potential_colour_cues=sum(r['colour_name_cue'] for r in sourcebook),
        old_cub=sum(bool(r['prior_cub_identity']) for r in sourcebook),spectrum_columns=len(obs.columns)-1,wavelength=[float(wl[0]),float(wl[-1]),len(wl)],
        key=ids,linked=[r['name'] for r in linked],book_pair_capacity={k:pairs(items,k) for k in ['genus','family']},paired_upper=upper,
        plotted_species=len(figs),coded_peaks=dict(Counter(str(v['peak']) for v in figs.values())),figure_book=len([r for r in sourcebook if r['peak']]),
        unknown_spectra=sum(bool(r['source_id']) and not r['source_key_verified'] for r in items),total_cases=len(items),qualified_pairs=0,new_model_runs=0)
    save(OUT/'conclusion.json',numeric)
    write_lines(OUT/'case_results.jsonl',items)
    print('Measured',numeric['spectrum_columns'],'native spectra;',len(linked),'book crosswalks;',len(upper['family']),'family pairs. Proxy',proxy['metrics'],flush=True)

if __name__=='__main__':analyse()
