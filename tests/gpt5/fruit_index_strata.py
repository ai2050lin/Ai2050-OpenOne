"""Prospective family-index search for exact, four-panel fruit-colour controls."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from html import unescape
from itertools import combinations
from pathlib import Path
import hashlib
import json
import re
import shutil
from time import monotonic
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED

import networkx as nx
from tokenizers import Tokenizer
import fruit_pair_length_gaps as gaps
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
    read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

prev=gaps.source
bot=prev.source
OUT=prev.OUT.parent/'fruit_index_strata_v1'
METHOD='fruit-index-strata.v1'
RUN='fruit-index-strata-v1'
LIMIT=360
PAGE_LIMIT=6
RULE='Use NC State public directory query for each of the 25 families represented by the 62 frozen gaps. Up to six pages per family. Screen exact species binomials only. Prefer exact common/Latin name lengths matching a recorded deficit in that family. Rank candidates without observing fruit facts or outputs, favour different genera, cap 360 new detail pages. Missing common aliases on listing may cause a miss. Use a broad alias ambiguity index, accepted GBIF identity and corroborated alias, actual listed fruit colours, original cue filters and tokenizers. All four panels must match in palette size and name word/token counts, opposite membership of red, actual same family and different genera. Count maximum disjoint genus pairs with neither genus seen in the previous paired-model designs. Require >=12 prior to behavioral collection. No forward or lockbox access.'


def native_lengths():
    qs=lines(prev.OUT/'questions.jsonl')
    seeds={(q['mode'],q['frame']):q for q in qs}
    mdl=prev.previous.MDL/'tokenizer.json'
    assert file_sha(mdl)==read(prev.OUT/'protocol.json')['acquisition']['tokenizer_sha256']
    tok=Tokenizer.from_file(str(mdl))
    @lru_cache(maxsize=None)
    def length(name,mode):
        out=[]
        for frame in (0,1):
            q=seeds[mode,frame];field='\nPlant: '+q['display']+'.\n'
            assert q['actual_input'].count(field)==1
            text=q['actual_input'].replace(field,'\nPlant: '+name+'.\n')
            row=prev.previous.name_sites(dict(display=name,actual_input=text,input_ids=tok.encode(text,add_special_tokens=False).ids),tok)
            out.append(len(row['span']))
        return tuple(out)
    return length


def directory(families,log):
    pf=OUT/'directory.json'
    if pf.exists():return read(pf)
    cards=defaultdict(lambda:dict(queries=set(),aliases=set()))
    evidence=[]
    start=monotonic()
    for j,fam in enumerate(families,1):
        for page in range(1,PAGE_LIMIT+1):
            rsp=bot.source.request('https://plants.ces.ncsu.edu/find_a_plant/',dict(q=fam,page=page))
            rsp.raise_for_status()
            html=rsp.content.decode('utf8')
            articles=re.findall(r'<article class="plant plant-card">(.*?)</article>',html,re.S)
            if not articles:raise ValueError('Unexpected directory markup '+fam)
            names=[]
            for a in articles:
                m=re.search(r'<a class="plant-card_link"[^>]*>\s*<h2>\s*<em>([^<]*)</em>',a)
                if not m or not re.fullmatch(r'[A-Z][a-z]+ [a-z]+(?:-[a-z]+)?',m[1]):continue
                n=m[1];names.append(n);cards[n]['queries'].add(fam)
                for alias in re.findall(r'<a href="/plants/[^"]+/common-name/[^"]+">([^<]+)</a>',a):
                    cards[n]['aliases'].add(unescape(alias))
            next_page=bool(re.search(r'href="[^"]*page='+str(page+1)+r'(?:&[^"]*)?"[^>]*>\s*<i class="fa fa-chevron-right',html))
            evidence.append(dict(query=fam,page=page,url=rsp.url,detail_names=names,next_page=next_page,
                                 page_sha256=hashlib.sha256(rsp.content).hexdigest()))
            if not next_page:break
        elapsed=monotonic()-start
        log(f'Index families {j}/{len(families)}, elapsed {elapsed:.0f}s, ETA {elapsed*(len(families)-j)/j:.0f}s')
    obj=dict(cards={n:{k:sorted(v) for k,v in row.items()} for n,row in cards.items()},pages=evidence)
    save(pf,obj);return obj


def identity_ok(alias,taxon):
    s=bot.norm(alias)
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",alias) and 'cultivar' not in s and
                not bot.DIRECT.search(s) and set(s.split()).isdisjoint(taxon.lower().split()))


def inspect_sources(log,old,exclude):
    demands=lines(gaps.OUT/'case_results.jsonl')
    lengths=native_lengths()
    slots=defaultdict(set)
    for r in demands:
        f=r['features']
        slots[f['family']].add((tuple(f['common_tokens']),tuple(f['latin_tokens']),tuple(f['word_counts'])))
    index=directory(sorted(slots),log)
    previous_names={r['taxon'] for r in old}
    by_genus=defaultdict(list)
    names=defaultdict(set)
    for taxon,card in index['cards'].items():
        for alias in card['aliases']: names[bot.norm(alias)].add(taxon)
        genus,epithet=taxon.split()
        if taxon in previous_names or genus in exclude or bot.LATIN.search(epithet):continue
        latent=lengths(taxon,'latin');words=len(taxon.split())
        fits=[]
        for alias in card['aliases']:
            if not identity_ok(alias,taxon):continue
            common=lengths(alias,'common')
            key=(common,latent,(len(alias.split()),)*2+(words,)*2)
            fits.extend((fam,alias) for fam in card['queries'] if key in slots[fam])
        priority=0 if fits else 1
        by_genus[genus].append((priority,digest('fruit-gap-directory|'+taxon),taxon,sorted(set(fits))))
    ranked=[]
    for pool in by_genus.values():
        for n,(p,h,t,fits) in enumerate(sorted(pool)):
            ranked.append((p,n,h,t,fits))
    ranked.sort()
    selected=[r[3] for r in ranked[:LIMIT]]
    save(OUT/'queue.json',dict(selected=selected,remaining=[r[3] for r in ranked[LIMIT:]],priority={r[3]:r[4] for r in ranked}))
    start=monotonic();loc=bot.source.OUT
    log(f'Species 0/{len(selected)}, elapsed 0s, ETA pending')
    try:
        bot.source.OUT=OUT
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,_ in enumerate(pool.map(bot.source.obtain,selected),1):
                if i==1 or i%16==0 or i==len(selected):
                    elapsed=monotonic()-start
                    log(f'Species {i}/{len(selected)}, elapsed {elapsed:.0f}s, ETA {elapsed*(len(selected)-i)/i:.0f}s')
    finally:bot.source.OUT=loc
    new=[read(OUT/'source'/('-'.join(s.lower().split())+'.json')) for s in selected]
    for r in old+new:
        for a in r.get('aliases',[]):names[bot.norm(a)].add(r.get('page_name') or r['taxon'])
    opts=[];discard=Counter()
    for r in old+new:
        t=r['taxon'];g,e=t.split(maxsplit=1)
        vals=r.get('fields',{}).get('Fruit Color',[])
        family=r.get('gbif_match',{}).get('family')
        if g in exclude:reason='previous exposure'
        elif r['state']!='accepted' or not family:reason='identity or source missing'
        elif family not in slots or bot.LATIN.search(e):reason='outside families or hue cue'
        elif not vals or any(v not in bot.MAPPING for v in vals) or len({bot.MAPPING[v] for v in vals})>3:reason='palette missing or broad'
        else:
            gbif={bot.norm(a['name']) for a in r.get('english',[])}
            aliases=[a for a in sorted(set(r['aliases'])) if identity_ok(a,t) and bot.norm(a) in gbif and len(names[bot.norm(a)])==1]
            if aliases:
                for a in aliases:
                    opts.append(dict(genus=g,taxon=t,alias=a,family=family,colors=sorted({bot.MAPPING[v] for v in vals}),
                        lengths=[list(lengths(a,'common')),list(lengths(t,'latin'))],words=[len(a.split()),2],
                        page=r['resolved_page'],gbif=r['vernacular_url'],gbif_id=r['gbif_match']['usageKey'],source_new=t not in previous_names))
                continue
            reason='missing or ambiguous alias'
        discard[reason]+=1
    # Genus vertices are shared even when different species or aliases provide multiple feasible edges.
    groups=defaultdict(list);edges={}
    for r in opts:groups[r['family'],len(r['colors']),tuple(r['words']),*map(tuple,r['lengths'])].append(r)
    for group in groups.values():
        for a,b in combinations(group,2):
            if a['genus']==b['genus'] or ('red' in a['colors'])==('red' in b['colors']):continue
            pair=sorted([a,b],key=lambda z:z['genus'])
            edges.setdefault(tuple(r['genus'] for r in pair),pair)
    graph=nx.Graph();graph.add_edges_from(sorted(edges))
    pairs=[edges[e] for e in sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True))]
    assert len({r['genus'] for pair in pairs for r in pair})==2*len(pairs)
    write_questions(OUT/'case_results.jsonl',opts)
    with ZipFile(OUT/'new-source-facts.zip','w',ZIP_DEFLATED) as z:
        for t in selected:
            p=OUT/'source'/('-'.join(t.lower().split())+'.json');z.write(p,p.name)
    save(OUT/'conclusion.json',dict(pages=len(index['pages']),index_species=len(index['cards']),old_sources=len(old),new_species=len(new),
        source_states=dict(Counter(r['state'] for r in new)),queue_remaining=len(ranked)-len(selected),rejections=dict(discard),
        eligible_genera=len({r['genus'] for r in opts}),edges=len(edges),max_pairs=len(pairs),pairs=pairs,
        material_gate=len(pairs)>=12,required=12,new_gpu_seconds=0))


def main():
    checked_dir(OUT/'source',128*2**20,operation='公开植物目录定向核实果色')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    manifests={}
    for directory_,rid,required in [(gaps.OUT,gaps.RUN,['case_results.jsonl','protocol.json']),(prev.OUT,prev.RUN,['public-source-facts.zip','questions.jsonl','protocol.json'])]:
        receipt=cli.request('/runs/'+rid+'/receipt?verify=true')
        assert receipt['readback_verified'] and receipt['receipt_sha256']==read(directory_/'readback.json')['receipt_sha256']
        files={x['name']:x['sha256'] for x in receipt['artifacts']}
        for n in required:assert file_sha(directory_/n)==files[n]
        manifests[rid]=receipt['receipt_sha256']
    matpath=prev.previous.OUT/'material.json'
    loc=read(prev.previous.OUT/'run-location.json')
    h=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert h['readback_verified'] and file_sha(matpath)==next(x['sha256'] for x in h['artifacts'] if x['name']=='material.json')
    mat=read(matpath);exclude=set(mat['excluded_genera'])|{r['genus'] for r in mat['held']+mat['fit']}
    settings=dict(rule=RULE,parents=manifests,exposure_roster_sha256=file_sha(matpath),cap=LIMIT,page_limit=PAGE_LIMIT)
    if not (OUT/'registration.json').exists():
        q={}
        for k,v in [('method',METHOD),('q','果色'),('q','严格配对')]:
            rr=cli.request('/runs?'+urlencode({k:v,'limit':100}));q[v]=dict(total=rr['total'],ids=[i['id'] for i in rr['items']])
        if q[METHOD]['total']:raise ValueError('Existing matching study')
        save(OUT/'centre-search.json',q)
        plan=read(prev.OUT/'protocol.json')
        plan.update(title='按缺口从植物目录检索四面板同科异色新属',objective=RULE,criteria='At least 12 independent exact genus pairs before model behavior testing.',
            principle='Directory aliases rank attributed species checks before fruit colour is known. Verify accepted species and official fields before exact graph matching.',
            hypothesis='Directory-guided sampling yields exact pair candidates absent from the earlier hand-built lists.',
            alternatives='The directory only displays some English names. Some botanical sets combine maturation stages.',
            analysis=dict(method_version=METHOD,selection=settings,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(settings),required_artifact_roles=['questions','case_results','protocol','script','log','reproducibility','results']))
        validate_plan(plan);chk=cli.preflight(plan)
        assert any(m['run_id']==gaps.RUN and 'same_acquisition_key' in m['reasons'] for m in chk['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',chk)
        save(OUT/'registration.json',cli.start(chk,RUN,'analysis_only','从缺口出发按索引筛选，不重复获取已归档物种或运行模型。',gaps.RUN))
    plan=read(OUT/'protocol.json')
    assert plan['analysis']['code_sha256']==file_sha(Path(__file__)) and plan['analysis']['selection']==settings
    with ZipFile(prev.OUT/'public-source-facts.zip') as z:old=[json.loads(z.read(n)) for n in z.namelist()]
    with (OUT/'runtime.log').open('a',encoding='utf8') as stream:
        def log(msg):print(msg,file=stream,flush=True);print(msg,flush=True)
        inspect_sources(log,old,exclude)
    shutil.copyfile(prev.OUT/'questions.jsonl',OUT/'questions.jsonl')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','runtime.log':'log',
          'registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility','queue.json':'reproducibility',
          'directory.json':'reproducibility','new-source-facts.zip':'reproducibility'}
    for p in [Path(__file__),Path(bot.source.__file__)]:
        shutil.copyfile(p,OUT/p.name);roles[p.name]='script' if p==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    h=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','公开植物检索与严格同科四面板匹配。')
    readback(center,OUT,RUN,h);print('Verified',h['receipt_sha256'],read(OUT/'conclusion.json')['max_pairs'])


if __name__=='__main__':main()
