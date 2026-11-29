"""Audit shared vouchers and part/colour references under frozen conditions."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import re

from bird_multisource_inventory import D, ENTRY, PARENT, file_sha, local, read, save
from bird_multisource_scans import HEADER
from bird_part_material import PARTS

def groups():return defaultdict(set)
def source_rows():
    records=read(D/'source-files.json')
    report=read(D/'measurement.json')
    for idx,f in enumerate(records):
        p=D/'shards'/(local(f).stem+'.jsonl.gz')
        assert next(m['digest'] for m in report['files'] if m['path']==f['path'])==file_sha(p)
        with gzip.open(p,'rt',encoding='utf8') as inp:
            for line in inp:yield idx,dict(zip(HEADER,json.loads(line),strict=True))

def agreed_hue(d):
    tr={h:len(v) for h,v in d['train'].items()};test={h:len(v) for h,v in d['held'].items()}
    top=sorted(tr.values(),reverse=True);h=d['mode'];n=sum(top);m=sum(test.values())
    if h and n>=10 and tr[h]>=.65*n and tr[h]-(top[1] if len(top)>1 else 0)>=.25*n and m>=8 and test.get(h,0)>=.60*m:return h
    return None

# Curated genus-only reclassifications explicitly itemised by the AOU committee.
# Omit petechia, which later split, and do not extrapolate a change to a genus.
AOU='https://academic.oup.com/auk/article/128/3/600/5148618'
SPLIT='https://doi.org/10.1093/ornithology/ukag037'
ALIAS={'dendroica '+s:'setophaga '+s for s in 'kirtlandii tigrina cerulea magnolia castanea fusca pensylvanica striata caerulescens palmarum pinus discolor'.split()}
ALIAS.update({'parula americana':'setophaga americana','wilsonia citrina':'setophaga citrina'})
SPLIT_NAMES={'dendroica petechia','setophaga petechia','setophaga aestiva'}
def main():
    assert read(D/'protocol.json')['entrypoint_sha256']==file_sha(ENTRY)
    photo=[json.loads(s) for s in (PARENT/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    names={x['scientific'].lower():x for x in photo if x['scientific']}
    assert len(names)==sum(bool(x['scientific']) for x in photo)
    ids=groups();sources=groups();by_hash=groups();without_voucher=set();sxids=groups();rowstats=defaultdict(Counter);patches=defaultdict(Counter);inst=groups();angle=groups();alternates=groups();catalog_stats=Counter()
    for idx,r in source_rows():
        v=r['id'];s=r['jetz'];h=r['spectrum'];x=r['sex'];src=r['source']
        rowstats[idx]['rows']+=1;rowstats[idx]['qualified_identifier_rows']+=bool(v)
        if s:alternates[s].add(r['original'])
        if r['instrument']:inst[idx].add(r['instrument'])
        if r['angle']:angle[idx].add(r['angle'])
        patches[idx][r['patch']]+=1
        if v:
            if s:ids[v].add(ALIAS.get(s,s))
            if x:sxids[v].add(x)
            sources[v].add(src)
        if h:
            if v:by_hash[h].add(v)
            else:without_voucher.add(h)
    collisions={v for v in ids if len(ids[v])>1 or len(sxids[v])>1}
    repeated={h:v for h,v in by_hash.items() if len(v)>1}
    suspects=collisions|{i for vs in repeated.values() for i in vs}
    # Unattributed repeats could be the same or another physical bird. Conservatively remove.
    with_missing={v for h in without_voucher for v in by_hash.get(h,())}
    suspects|=with_missing
    save(D/'identity-exclusions.json',dict(species_or_sex_conflict=sorted(collisions),same_curve_different_vouchers={h:sorted(v) for h,v in repeated.items()},same_curve_unassigned=sorted(with_missing),vouchers_multiple_sources={v:sorted(x) for v,x in sources.items() if len(x)>1}))
    save(D/'taxonomy.json',dict(authority=AOU,split_check=SPLIT,excluded=sorted(SPLIT_NAMES),genus_transfers=ALIAS,original_by_standard={s:sorted(v) for s,v in alternates.items()}))
    banks={k:defaultdict(lambda:defaultdict(set)) for k in ('literal','authority')}
    supported=groups();allpart=groups();num=Counter()
    samplefiles=read(D/'source-files.json')
    keep=D/'matched-native-rows.jsonl.gz'
    with gzip.open(keep,'wt',encoding='utf8',compresslevel=4) as dp:
        for idx,r in source_rows():
            s=r['jetz'];v=r['id'];sx=r['sex'];p=r['patch']
            if s in SPLIT_NAMES:continue
            dest=ALIAS.get(s,s)
            options={t for t in (s,dest) if t in names}
            if len(options)!=1 or p not in PARTS or not r['spectrum']:continue
            target=next(iter(options));allpart[idx].add((target,p))
            if v in suspects or not sx or not v:continue
            pair=(target,p);banks['authority'][pair][sx].add(v)
            if target==s:banks['literal'][pair][sx].add(v)
            supported[idx].add(v);num[idx]+=1
            dp.write(json.dumps(dict(file=idx,row=r['row'],sheet=r['sheet'],member=r['book'],taxon=target,part=p,sex=sx,voucher=v,source=r['source'],spectral_sha=r['spectrum'],join='literal' if target==s else 'AOU-52'),ensure_ascii=False,separators=(',',':'))+'\n')
    cases=[];summary={}
    for mode,bank in banks.items():
        levels={k:[] for k in ('photo','matched','paired_sex','name_clean')}
        for bird in photo:
            s=(bird['scientific'] or '').lower()
            for p,obs in bird['parts'].items():
                h=agreed_hue(obs);donors=bank[(s,p)];nm=len(donors['male']);nf=len(donors['female'])
                rec=dict(mode=mode,bird=bird['bird'],name=bird['name'],taxon=s,patch=p,hue=h,clean_name=bird['eligible_name'],male=sorted(donors['male']),female=sorted(donors['female']),source_photo_ids={'train':obs['train'],'held':obs['held']})
                cases.append(rec)
                if not h or not s or s in SPLIT_NAMES:continue
                levels['photo'].append(rec)
                if nm+nf:levels['matched'].append(rec)
                if min(nm,nf)>=2:
                    levels['paired_sex'].append(rec)
                    if bird['eligible_name']:levels['name_clean'].append(rec)
        summary[mode]={}
        for lev,rr in levels.items():
            sp={v['taxon'] for v in rr};hues=groups();palette=groups()
            for v in rr:
                hues[v['hue']].add(v['taxon'].split()[0])
                palette[v['taxon']].add(v['hue'])
            g=len({s.split()[0] for s in sp})
            summary[mode][lev]=dict(species=len(sp),genera=g,cells=len(rr),different_parts_species=sum(len(cs)>=2 for cs in palette.values()),hues={h:len(v) for h,v in hues.items()},gate=(g>=48 and sum(len(v)>=4 for v in hues.values())>=4))
    with gzip.open(D/'case_results.jsonl.gz','wt',encoding='utf8') as out:
        for v in cases:out.write(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
    rows=[]
    for i,r in enumerate(samplefiles):
        rows.append(dict(index=i,source=r['path'],**rowstats[i],patches=dict(patches[i]),angle=sorted(angle[i]),instruments=sorted(inst[i]),supported_vouchers=len(supported[i]),matched_species_parts=len(allpart[i]),matched_scans=num[i]))
    save(D/'contributors.json',rows)
    s=dict(run=read(D/'registration.json')['id'],method=file_sha(Path(__file__)),files=len(rows),original_rows=sum(x['rows'] for x in rows),identified_vouchers=len(ids),multi_source=sum(len(x)>1 for x in sources.values()),conflicting=len(collisions),duplicate_signatures=len(repeated),also_unvouchered=len(with_missing),excluded=len(suspects),levels=summary,ready=summary['authority']['paired_sex']['gate'],model_forwards=0)
    save(D/'conclusion.json',s);print(json.dumps(s,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
