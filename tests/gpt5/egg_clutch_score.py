"""Frozen one-support-lot comparison, with explicit catalogue and location identity."""
from collections import Counter,defaultdict
from itertools import combinations
from math import asin,cos,radians,sin,sqrt
from pathlib import Path
import csv,io,json,re,zipfile
import numpy as np
from egg_clutch_identity import BASE,OUT,fold,hashed,read,save,table,file_sha,write_lines

GRID=np.arange(400,701)
MISSING='无模型原题与 token。先验收独立窝与同科异色物对。'

def number(v):
    try:
        n=float(v)
        return n if np.isfinite(n) else None
    except (ValueError,TypeError):return None

def one(vals):
    s={v for v in vals if v is not None and v!=''}
    return s.pop() if len(s)==1 else None

def point(lat,lon):
    a,b=number(lat),number(lon)
    return (round(a,2),round(b,2)) if a is not None and b is not None and abs(a)<=90 and abs(b)<=180 else None

def km(a,b):
    x,y=map(radians,a);u,v=map(radians,b)
    return 12742*asin(min(1,sqrt(sin((x-u)/2)**2+cos(x)*cos(u)*sin((y-v)/2)**2)))

def scan_data():
    data=defaultdict(lambda:defaultdict(dict));scans=[]
    with zipfile.ZipFile(OUT/'cleaned-ttt-spec-files.zip') as z:
        for fn in sorted(z.namelist()):
            if not fn.lower().endswith('.ttt'):continue
            lot,egg,rep=re.fullmatch(r'(E\d{5})([A-Z])(\d{4})\.ttt',Path(fn).name).groups()
            a=np.loadtxt(io.BytesIO(z.read(fn)),delimiter=';',skiprows=7)
            assert a.shape[1]==5 and np.all(np.diff(a[:,0])>0)
            wl,dark,ref,sample,pct=a.T
            rr=dict(file=fn,lot=lot,egg=egg,rep=rep,n=len(wl),range_nm=[wl[0],wl[-1]],raw_sha=__import__('hashlib').sha256(z.read(fn)).hexdigest())
            if wl[0]<=400 and wl[-1]>=700 and np.isfinite(pct[(wl>=399)&(wl<=701)]).all():
                y=np.interp(GRID,wl,pct);mask=(wl>=400)&(wl<=700)&(np.abs(ref-dark)>1)
                err=np.abs(100*(sample[mask]-dark[mask])/(ref[mask]-dark[mask])-pct[mask])
                rr.update(fraction_below_zero=float((y<0).mean()),fraction_over_100=float((y>100).mean()),formula_median_absolute_pct=float(np.median(err)) if len(err) else None)
                assert rep not in data[lot][egg];data[lot][egg][rep]=y
            scans.append(rr)
    return data,scans

def collect():
    photo_rows=table('EvocolData.xlsx','EggData')[1:]
    species_family=defaultdict(set)
    for _,r in photo_rows:
        if r.get('A') and r.get('C'):species_family[r['A'].strip()].add(r['C'].strip())
    supplemental=defaultdict(list)
    for i,r in table('SuppMattEvoCol.xlsx','SM1')[1:]:
        if r.get('B'):supplemental[r['B'].strip()].append((i,r))
    museum=defaultdict(list)
    for i,r in table('EvocolData.xlsx','Museum')[1:]:
        if r.get('A'):museum[r['A'].strip()].append((i,r))
    old=BASE/'eggshell_source_audit_v1'
    with (old/'taxonomy.csv').open(encoding='utf8',newline='') as f:tax={r['SCIENTIFIC_NAME']:r for r in csv.DictReader(f) if r['CATEGORY']=='species'}
    cub={r['taxon'].replace('_',' ') for r in map(json.loads,(BASE/'fresh_bird_identity_v1/species.jsonl').read_text('utf8').splitlines()) if r.get('taxon')}
    meta=read(OUT/'photo-directory.json');known_photos={Path(n).stem.removeprefix('IMG_') for n in meta['entries'] if n.upper().endswith('.JPG')}
    data,scans=scan_data();lot_ids=set(supplemental)|{s['lot'] for s in scans}
    lots=[];counts=Counter();by_species=defaultdict(set)
    for lot in sorted(lot_ids):
        sm=supplemental.get(lot,[]);mu=museum.get(lot,[])
        smnames={r['C'].strip() for _,r in sm if r.get('C')};munames={r['B'].strip() for _,r in mu if r.get('B')}
        taxon=one(smnames|munames)
        locs={x for _,r in sm for x in [point(r.get('F'),r.get('G'))] if x}
        other_locs={x for _,r in mu for x in [point(r.get('C'),r.get('D'))] if x}
        site=one(locs|other_locs);fam=one(species_family[taxon]);ids=sorted({r['K'].strip() for _,r in sm if r.get('K')})
        names=sorted({r['E'].strip() for _,r in sm if r.get('E')})
        if taxon:by_species[taxon].add(lot)
        letters=data.get(lot,{});complete=[np.mean([reps[k] for k in sorted(reps)],axis=0) for reps in letters.values() if set(reps)=={'0001','0002','0003'}]
        avg=np.mean(complete,axis=0).tolist() if complete else None
        flags=[]
        if not sm:flags.append('缺 SM1 逐窝身份')
        if not taxon:flags.append('物种缺失或相冲突')
        if not site:flags.append('产地缺失或相冲突')
        if not avg:flags.append('缺完整三次测量的蛋壳谱')
        if not fam:flags.append('作者科名缺失或有歧义')
        if len(complete)<len(letters):flags.append('不完整的蛋编号保留为诊断')
        if not set(ids)&known_photos:flags.append('配套照片目录未检得相同照片号')
        if taxon and taxon not in tax:flags.append('现行学名未精确联结')
        usable=bool(taxon and site and fam and avg and sm and all(r.get('A')=='ANWC' for _,r in sm))
        lots.append(dict(case_id='lot-'+lot,id=lot,kind='lot',taxon=taxon,all_names=sorted(smnames|munames),english=names,family=fam,fold=fold(fam),site=site,sites_all=sorted(locs|other_locs),year=sorted({r['H'] for _,r in sm if r.get('H')}),sm_rows=[i for i,_ in sm],museum_rows=[i for i,_ in mu],photos=ids,photo_file=sorted(set(ids)&known_photos),recognized=bool(taxon in tax),prior_cub=taxon in cub,egg_letters={k:sorted(v.keys()) for k,v in letters.items()},complete_eggs=len(complete),spectrum=avg,usable=usable,flags=flags,model_measured=False,model_reason=MISSING))
    photos=[]
    for i,r in photo_rows:
        taxon=(r.get('A') or '').strip();fam=(r.get('C') or '').strip() or None
        rgb=[number(r.get(k)) for k in 'PQR']
        choices=sorted(by_species[taxon])
        photos.append(dict(case_id='photo-row-'+str(i),id=str(i),kind='photo',taxon=taxon,english=[tax[taxon]['COMMON_NAME']] if taxon in tax else [],family=fam,fold=fold(fam),book=r.get('D'),rgb=rgb,whole_rgb=[number(r.get(k)) for k in 'JKL'],spot_area=number(r.get('I')),single_possible_lot=choices[0] if len(choices)==1 else None,possible_lot_count=len(choices),flags=['相机值来自原工作表行；没有逐蛋馆藏号或照片号'],model_measured=False,model_reason=MISSING))
    return lots,photos,scans

def rms(a,b):return float(np.sqrt(np.mean(np.square(np.array(a['spectrum'])-np.array(b['spectrum'])))))

def predict(lots):
    groups=defaultdict(list);support=[];held=[]
    for r in lots:
        if r['usable']:groups[r['taxon']].append(r)
    for taxon,rs in groups.items():
        selected=min({r['site'] for r in rs},key=lambda s:(hashed(taxon+'|'+repr(s)),s))
        for r in rs:
            r['role']='support' if r['site']==selected else 'held'
            (support if r['role']=='support' else held).append(r)
    comparisons=[]
    for t in held:
        ds=[(r,km(t['site'],r['site'])) for r in support if r['family']==t['family']]
        own=[(r,d) for r,d in ds if d>=10 and r['taxon']==t['taxon']]
        near=[(r,d) for r,d in ds if d>=10 and r['taxon']!=t['taxon']]
        gen=[v for v in near if v[0]['taxon'].split()[0]==t['taxon'].split()[0]]
        if not own or not near:
            t['flags'].append('留出窝缺至少相隔 10 km 的同种或同科对照')
            continue
        _,a,b,da,db=min(((abs(np.log((1+da)/(1+db))),da+db,a['id'],b['id']),a,b,da,db) for a,da in own for b,db in (gen or near))
        e1,e2=rms(t,a),rms(t,b)
        v=dict(lot=t['id'],taxon=t['taxon'],family=t['family'],fold=t['fold'],own=a['id'],rival=b['id'],near_taxon=b['taxon'],rank='genus' if gen else 'family',own_km=da,rival_km=db,distance_ratio=max(da,db)/min(da,db),own_rmse=e1,near_rmse=e2,improvement=e2-e1)
        comparisons.append(v);t['comparison']=v
    return comparisons,support,held

def summary(vs):
    families=defaultdict(lambda:defaultdict(list))
    for r in vs:families[r['family']][r['taxon']].append(r)
    def calc(k):return [np.mean([np.mean([r[k] for r in rs]) for rs in ts.values()]) for _,ts in sorted(families.items())]
    names=['own_rmse','near_rmse','improvement'];m={k:float(np.mean(calc(k))) if vs else None for k in names}
    dif=calc('improvement');ci=np.quantile(np.random.default_rng(3229).choice(dif,(5000,len(dif))).mean(axis=1),[.025,.975]).tolist() if dif else None
    return dict(lots=len(vs),taxa=len({r['taxon'] for r in vs}),families=len(families),wins=sum(r['improvement']>0 for r in vs),**m,ci95=ci)

def analyse():
    assert (OUT/'registration.json').is_file()
    p=read(OUT/'protocol.json');sel=p['analysis']['selection']
    assert all(file_sha(Path(__file__).with_name(n))==sha for n,sha in sel['deps'].items())
    inputs=read(OUT/'sources.json')|read(OUT/'spectra-source.json')
    assert all(file_sha(OUT/n)==inputs[n]['sha256'] for n in ('EvocolData.xlsx','SuppMattEvoCol.xlsx','cleaned-ttt-spec-files.zip'))
    lots,photos,scans=collect()
    expected={json.loads(s)['case_id'] for s in (OUT/'questions.jsonl').read_text('utf8').splitlines()};assert expected=={r['case_id'] for r in lots+photos}
    vs,sup,held=predict(lots)
    stats={}
    for stage in ('discovery','confirm','all'):
        v=[r for r in vs if stage=='all' or r['fold']==stage]
        stats[stage]={k:summary([r for r in v if test(r)]) for k,test in [('overall',lambda r:True),('geo_matched',lambda r:r['distance_ratio']<=2),('genus',lambda r:r['rank']=='genus'),('family_only',lambda r:r['rank']=='family')]}
    eligible=[r for r in lots if r['usable']]
    two=defaultdict(set)
    for t in held:two[t['family']].add(t['taxon'])
    panels=[];upper={f:sorted(ts) for f,ts in two.items() if len(ts)>=2}
    for f,ts in sorted(upper.items()):
        a,b=min(combinations(sorted(ts),2),key=lambda v:(hashed('|'.join(v)),v))
        rec=[]
        for t in held:
            if t['taxon'] not in (a,b):continue
            own=[r for r in sup if r['taxon']==t['taxon'] and km(r['site'],t['site'])>=10]
            alt=[r for r in sup if r['taxon'] in (a,b) and r['taxon']!=t['taxon'] and km(r['site'],t['site'])>=10]
            if not own or not alt:continue
            da,db=min(((x,y) for x in own for y in alt),key=lambda xy:(abs(np.log((1+km(t['site'],xy[0]['site']))/(1+km(t['site'],xy[1]['site'])))),xy[0]['id'],xy[1]['id']))
            rec.append(dict(target=t['id'],taxon=t['taxon'],own=da['id'],other=db['id'],correct=rms(t,da)<rms(t,db)))
        panels.append(dict(family=f,pair=[a,b],held=rec,both_directions=all(any(x['taxon']==t for x in rec) for t in [a,b]) and all(x['correct'] for x in rec)))
    assert len(upper)<24 or not any(r.get('ground_colour_name_validated') for r in photos)
    c=dict(lots=len(lots),meta_lots=sum(bool(r['sm_rows']) for r in lots),scan_lots=len({r['lot'] for r in scans}),scans=len(scans),scan_eggs=len({(r['lot'],r['egg']) for r in scans}),usable_lots=len(eligible),usable_species=len({r['taxon'] for r in eligible}),usable_families=len({r['family'] for r in eligible}),calibration_lots=len(sup),held_lots=len(held),raw_spectrum_lots=sum(bool(r['spectrum']) for r in lots),complete_eggs=sum(r['complete_eggs'] for r in lots),book_photos=len(photos),rgb_rows=sum(all(v is not None for v in r['rgb']) for r in photos),camera_species=len({r['taxon'] for r in photos if r['taxon']}),camera_unique_lot=sum(bool(r['single_possible_lot']) for r in photos),metadata_records=sum(len(r['sm_rows']) for r in lots),metadata_species=len({n for r in lots for n in r['all_names']}),photo_files=sum(bool(r['photo_file']) for r in lots),figure_words=dict(Counter(r['book'] for r in photos if r['book'])),two_site_taxa=sum(map(len,two.values())),families_with_two_taxa=len(upper),physical_pairs=panels,strict_qwen_pairs=0,model_runs=0,stats=stats,semantics='Manual names describe overall photographed appearance. No independently identified typical human ground-colour labels for the tested families.')
    write_lines(OUT/'case_results.jsonl',lots+photos);write_lines(OUT/'scans.jsonl',scans);save(OUT/'comparisons.json',vs);save(OUT/'conclusion.json',c)
    print('Independent clutches:',len(eligible),'physical pair upper:',len(upper),'held:',stats['confirm'],flush=True)

if __name__=='__main__':analyse()
