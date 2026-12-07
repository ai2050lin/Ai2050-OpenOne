"""Check the identity of PalmTraits and screen a new botanical family for strict red controls."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import StringIO
from itertools import combinations
from pathlib import Path
import re
import shutil
from time import monotonic
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import json
import networkx as nx
import requests

import fruit_directory_completion as prev
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

old=prev.parent
OUT=prev.OUT.parent/'palm_ripe_source_capacity_v1'
METHOD='palm-ripe-source-capacity.v1'
RUN='palm-ripe-source-capacity-v1'
URL='https://raw.githubusercontent.com/junyinglim/PalmTraitsDemo/master/data/PalmTraits_1.0.txt'
METADATA='https://datadryad.org/api/v2/files/108663'
MD5='2b925d1f011bb92a9961971a095863df'
RULE='Prospective source-only feasibility screen of Arecaceae. Verify author PalmTraits data against original Dryad file size and MD5 after CRLF normalization. For new unexposed binomials select only one exact basic English MainFruitColors token with same hue appearing literally in FruitColorDescription; preserve compound or immature sources as pending. Compute LATIN-length-only upper bound for the single-listed-colour pool before common names or botanical confirmation. Find the intersection with exact binomials from up to six pages of the NC State Arecaceae directory. Reuse all already gathered facts; audit up to 80 new intersections, one species per genus before repeats. Require exact accepted GBIF identity, corroborated non-cue common alias unambiguous across both directories and prior source material, and NC State listing the same single fruit hue. Recompute four-panel lengths and maximum disjoint genus matching. Even these pairs require independent ripe fruit-body documentation; do not count them as mature material or authorize GPU. Keep missing intersections and source disagreements.'
COLORS=set(old.prev.previous.parent.layers.COLORS)


def main():
    checked_dir(OUT/'source',96*2**20,operation='棕榈成熟果色资料来源与候选容量')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    origins=[prev.verify(cli,prev.OUT,prev.RUN,['new-source-facts.zip','directory.json','protocol.json','questions.jsonl']),
             prev.verify(cli,old.OUT,old.RUN,['new-source-facts.zip']),
             prev.verify(cli,old.prev.OUT,old.prev.RUN,['public-source-facts.zip'])]
    location=read(old.prev.previous.OUT/'run-location.json')
    origins.append(prev.verify(cli,old.prev.previous.OUT,location['run_id'],['material.json']))
    rule=dict(rule=RULE,parent=origins,source_url=URL,dryad=METADATA,expected_md5=MD5,old_functions=file_sha(Path(old.__file__)))
    if not (OUT/'registration.json').exists():
        hist={}
        for k,v in [('method',METHOD),('q','PalmTraits'),('q','成熟果色')]:
            r=cli.request('/runs?'+urlencode({k:v,'limit':100}));hist[v]=dict(total=r['total'],ids=[a['id'] for a in r['items']])
        if hist[METHOD]['total']:raise ValueError('Matching run already exists')
        save(OUT/'centre-search.json',hist)
        p=read(prev.OUT/'protocol.json')
        p.update(title='棕榈科独立果色资料与等长异色材料容量',objective=RULE,principle='Cross two independently curated colour sources; use the original prompt tokenizer and strict disjoint matching.',
                 criteria='Record each level of material availability and failures; no unconfirmed ripe-body pairs enter the material gate.',
                 hypothesis='A widely sampled family may provide multiple anatomically comparable, colour-opposed and name-matched pairs.',
                 alternatives='Compound hues, observations across maturation, unsupported common names and unequal coverage of a horticultural directory.',
                 analysis=dict(method_version=METHOD,selection=rule,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rule),required_artifact_roles=['questions','case_results','protocol','results','log','script','reproducibility']))
        validate_plan(p);check=cli.preflight(p);assert any(x['run_id']==prev.RUN and 'same_acquisition_key' in x['reasons'] for x in check['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',check);save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','新科及独立果色来源，复用旧问法与已核物种，不运行模型。',prev.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==rule and read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    req=requests.get(METADATA,timeout=20);req.raise_for_status();meta=req.json()
    req=requests.get(URL,timeout=20);req.raise_for_status()
    payload=req.content.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    assert meta['path']=='PalmTraits_1.0.txt' and meta['digest']==hashlib.md5(payload).hexdigest()==MD5 and len(payload)==int(meta['size'])
    (OUT/'PalmTraits_1.0.txt').write_bytes(payload)
    save(OUT/'source-identity.json',dict(dryad=METADATA,doi='10.5061/dryad.ts45225',license='CC0-1.0',author_copy=URL,md5=MD5,
         sha256=hashlib.sha256(payload).hexdigest(),author_copy_sha256=hashlib.sha256(req.content).hexdigest(),bytes=len(payload)))
    try:tab=payload.decode('utf-8-sig')
    except UnicodeDecodeError:tab=payload.decode('cp1252')
    old_records={}
    for zpath in (old.prev.OUT/'public-source-facts.zip',old.OUT/'new-source-facts.zip',prev.OUT/'new-source-facts.zip'):
        with ZipFile(zpath) as z:
            for n in z.namelist():
                rec=json.loads(z.read(n));old_records[rec['taxon']]=rec
    mat=read(old.prev.previous.OUT/'material.json')
    exclude=set(mat['excluded_genera'])|{r['genus'] for r in mat['held']+mat['fit']}
    lengths=old.native_lengths()
    shortlist={};reasons=Counter();rows=list(csv.DictReader(StringIO(tab),delimiter='\t'))
    for rec in rows:
        name=rec['SpecName'].strip();g=rec['accGenus'];word=rec['MainFruitColors'].lower().strip().replace('grey','gray')
        desc=rec['FruitColorDescription'].strip().lower().replace('grey','gray')
        if g in exclude:reason='prior genus'
        elif not re.fullmatch(r'[A-Z][a-z]+ [a-z-]+',name) or name!=g+' '+rec['accSpecies']:reason='not exact binomial'
        elif old.bot.LATIN.search(rec['accSpecies']):reason='Latin colour cue'
        elif word not in COLORS or not re.search(r'\b'+re.escape(word)+r'\b',desc):reason='missing or non-simple colour'
        else:
            shortlist[name]=dict(taxon=name,genus=g,colour=word,description=rec['FruitColorDescription'],latin_tokens=list(lengths(name,'latin')));continue
        reasons[reason]+=1
    def matching(edges):
        g=nx.Graph();g.add_edges_from(sorted(edges))
        return sorted(tuple(sorted(e)) for e in nx.max_weight_matching(g,maxcardinality=True))
    bylen=defaultdict(lambda:[set(),set()])
    for r in shortlist.values():bylen[tuple(r['latin_tokens'])][int(r['colour']=='red')].add(r['genus'])
    upper_edges={tuple(sorted((a,b))) for sides in bylen.values() for a in sides[0] for b in sides[1] if a!=b}
    upper=len(matching(upper_edges))
    with (OUT/'runtime.log').open('a',encoding='utf8') as stream:
        def log(msg):print(msg,file=stream,flush=True);print(msg,flush=True)
        original=old.OUT
        try:old.OUT=OUT;directory=old.directory(['Arecaceae'],log)
        finally:old.OUT=original
        all_names=set(directory['cards'])&set(shortlist)
        unseen=defaultdict(list)
        for n in sorted(all_names-set(old_records),key=lambda t:digest('palm-index-v1|'+t)):unseen[n.split()[0]].append(n)
        ranked=sorted((i,digest('palm-index-v1|'+n),n) for pool in unseen.values() for i,n in enumerate(pool))
        selected=[x[2] for x in ranked[:80]]
        save(OUT/'source-queue.json',dict(selected=selected,reused=sorted(all_names&set(old_records)),remaining=[x[2] for x in ranked[80:]]))
        new={};saved=old.bot.source.OUT;start=monotonic()
        try:
            old.bot.source.OUT=OUT;log(f'Palm species 0/{len(selected)}, elapsed 0s')
            with ThreadPoolExecutor(max_workers=3) as pool:
                for i,(_,n) in enumerate(zip(pool.map(old.bot.source.obtain,selected),selected),1):
                    new[n]=read(OUT/'source'/('-'.join(n.lower().split())+'.json'))
                    if i==1 or i%12==0 or i==len(selected):
                        dt=monotonic()-start;log(f'Palm species {i}/{len(selected)}, elapsed {dt:.1f}s, ETA {dt*(len(selected)-i)/i:.1f}s')
        finally:old.bot.source.OUT=saved
    records=old_records|new;aliases=defaultdict(set)
    for idx in (directory,read(prev.OUT/'directory.json')):
        for n,card in idx['cards'].items():
            for a in card['aliases']:aliases[old.bot.norm(a)].add(n)
    for n,r in records.items():
        for a in r.get('aliases',[]):aliases[old.bot.norm(a)].add(r.get('page_name') or n)
    opts=[];labels=Counter()
    for n,r in shortlist.items():
        if n not in all_names:status='not in directory'
        elif n not in records:status='detail not fetched'
        else:
            rec=records[n];match=rec.get('gbif_match',{})
            vals=rec.get('fields',{}).get('Fruit Color',[])
            if rec.get('state')!='accepted' or match.get('family')!='Arecaceae':status='current identity unverified'
            elif not vals:status='no second fruit colour'
            elif {old.bot.MAPPING.get(c) for c in vals}!={r['colour']}:status='colour sources do not give the same singleton'
            else:
                english={old.bot.norm(a['name']) for a in rec.get('english',[])}
                usable=[a for a in sorted(set(rec['aliases'])) if old.identity_ok(a,n) and old.bot.norm(a) in english and len(aliases[old.bot.norm(a)])==1]
                status='two-source name and hue' if usable else 'no independent unambiguous English alias'
                for a in usable:
                    opts.append(dict(taxon=n,genus=r['genus'],alias=a,colour=r['colour'],latin=r['latin_tokens'],common=list(lengths(a,'common')),
                                     words=len(a.split()),page=rec['resolved_page'],gbif=rec['vernacular_url']))
        r['status']=status;labels[status]+=1
    edges={}
    for a,b in combinations(opts,2):
        if a['genus']==b['genus'] or (a['colour']=='red')==(b['colour']=='red'):continue
        if any(a[k]!=b[k] for k in ('common','latin','words')):continue
        edges.setdefault(tuple(sorted((a['genus'],b['genus']))),[a,b])
    pairs=[edges[e] for e in matching(edges)]
    assert len(pairs)<=upper
    write_questions(OUT/'case_results.jsonl',list(shortlist.values()))
    save(OUT/'paired-options.json',dict(options=opts,pairs=pairs))
    save(OUT/'conclusion.json',dict(table_rows=len(rows),source_rows=len(shortlist),source_genera=len({r['genus'] for r in shortlist.values()}),
         exclusions=dict(reasons),latin_only_upper=upper,directory_species=len(directory['cards']),directory_end=not directory['pages'][-1]['next_page'],
         intersection=len(all_names),checked_new=len(new),reused=len(all_names&set(old_records)),source_checks=dict(labels),
         options=len(opts),exact_genus_pairs=len(pairs),mature_pairs_newly_verified=0,new_gpu_seconds=0))
    with ZipFile(OUT/'new-palm-facts.zip','w',ZIP_DEFLATED) as z:
        for n in selected:
            p=OUT/'source'/('-'.join(n.lower().split())+'.json');z.write(p,p.name)
    shutil.copyfile(prev.OUT/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(__file__,OUT/Path(__file__).name)
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','paired-options.json':'derived',
           'protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script','PalmTraits_1.0.txt':'reproducibility','source-identity.json':'reproducibility',
           'source-queue.json':'reproducibility','new-palm-facts.zip':'reproducibility','directory.json':'reproducibility','preflight.json':'reproducibility',
           'centre-search.json':'reproducibility','registration.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','棕榈科独立资料身份、词长上限与第二出处覆盖。')
    readback(center,OUT,RUN,rec);print('Verified',rec['receipt_sha256'],read(OUT/'conclusion.json'),flush=True)


if __name__=='__main__':main()
