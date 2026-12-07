"""Use the USDA palm identification catalogue as an extra independent vernacular source."""
from collections import defaultdict
from html import unescape
from itertools import combinations
from pathlib import Path
import re
import shutil
from urllib.parse import urljoin
import networkx as nx
import requests

import palm_nparks_mature_pairs as nparks
from green_source_shape_technical import (
    CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,
    save,validate_plan,write_questions,
)

OUT=nparks.OUT.parent/'palm_idtools_names_v1'
METHOD='palm-idtools-names.v1'
RUN='palm-idtools-names-v1'
INDEX='https://idtools.org/palm_id/index.cfm?packageID=1109'
SUPPLEMENTS={
    'Adonidia merrillii':('https://ask.ifas.ufl.edu/publication/st658',r'bright red fruits.{1,110}?ripen'),
    'Cyrtostachys renda':('https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:666411-1/general-information',r'fruits.{1,95}?becoming black when ripe'),
}
RULE=('Reuse all 20 exact accepted species with NParks singleton mature-fruit colour matching PalmTraits; '
      'fetch the entire US palm fact sheet index, extract all names for ambiguity, then verify exact scientific heading '
      'on candidates. Add an English name only if present on both the species-specific NParks and USDA IDtools fact '
      'sheets, with the original cue, ambiguity, family, words and Qwen token rules. Preserve original vetted options '
      'unless newly observed ambiguity invalidates a name. Exclude uncertain common names and botanical synonyms. '
      'Verify two independent organ and maturity descriptions for the closest earlier red/black pair. Counts in '
      'other sources, ripe fruit proof and strict pair gate are separate. No model run.')


def main():
    checked_dir(OUT,32*2**20,operation='棕榈实物鉴定目录英文名对照')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    verify=nparks.parent.prev.verify
    origin=verify(cli,nparks.OUT,'palm-nparks-ripe-pairs-v2',['case_results.jsonl','pair-witnesses.json','index.json','protocol.json'])
    old=nparks.parent.old
    alias_receipt=verify(cli,nparks.parent.prev.OUT,nparks.parent.prev.RUN,['directory.json'])
    selection=dict(rule=RULE,parents=[origin,alias_receipt],index=INDEX,supplements=SUPPLEMENTS)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(nparks.OUT/'protocol.json')
        p.update(title='美国棕榈鉴定图册的英文俗名与成熟果体定向复核',objective=RULE,criteria=RULE,
                 hypothesis='An independent taxonomic fact sheet may corroborate length-compatible names missing from the GBIF stream.',
                 alternatives='Taxonomic synonyms, colliding English names, describes the seed or coloured stalk, incompatible prompt lengths.',
                 analysis=dict(method_version=METHOD,selection=selection,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(selection),
                               required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(p);c=cli.preflight(p)
        assert any(v['run_id']=='palm-nparks-ripe-pairs-v2' and 'same_acquisition_key' in v['reasons'] for v in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c)
        save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','补有分类依据的英语普通名和成熟果体部位，对照四格长度。','palm-nparks-ripe-pairs-v2'))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    records={r['taxon']:r for r in nparks.parent.lines(nparks.OUT/'case_results.jsonl') if r['status'] in
             ('name evidence collected','no independent unambiguous usable English alias')}
    assert len(records)==20
    r=nparks.get(INDEX);r.raise_for_status()
    links={}
    for href,inner in re.findall(r'<a\b[^>]*href="([^"]*entityID=\d+[^"]*)"[^>]*>(.*?)</a>',r.text,re.I|re.S):
        name=nparks.clean(inner);link=urljoin(INDEX,unescape(href))
        if name and re.fullmatch(r'https://idtools\.org/palm_id/index\.cfm\?packageID=1109&entityID=\d+',link):
            links[name]=link
    assert len(links)>=75 and 'Adonidia merrillii' in links
    save(OUT/'index.json',dict(url=r.url,sha256=nparks.hashlib.sha256(r.content).hexdigest(),cards=links))
    lookup=defaultdict(set)
    norm=old.bot.norm
    for c in read(nparks.OUT/'index.json')['cards'].values():
        for a in c['aliases']:lookup[norm(a)].add(c['taxon'] or c['display'])
    for n,c in read(nparks.parent.prev.OUT/'directory.json')['cards'].items():
        for a in c['aliases']:lookup[norm(a)].add(n)
    for c in nparks.parent.lines(nparks.OUT/'case_results.jsonl'):
        for a in c.get('aliases',[]):lookup[norm(a)].add(c['title'] or c['taxon'])
    def read_sheet(item):
        n,url=item;res=dict(index_name=n,url=url,aliases=[])
        try:
            r=nparks.get(url);r.raise_for_status()
            pat=r'<h2\b[^>]*>\s*Common names?\s*</h2>\s*<p\b[^>]*>(.*?)</p>'
            field=re.search(pat,r.text,re.I|re.S)
            titles=[nparks.clean(x) for x in re.findall(r'<h1\b[^>]*>(.*?)</h1>',r.text,re.I|re.S)]
            res.update(sha256=nparks.hashlib.sha256(r.content).hexdigest(),titles=titles,verified=n in titles)
            if field:
                res['aliases']=[a.strip() for a in re.split('[,;]',nparks.clean(field[1])) if a.strip()]
        except requests.RequestException as exc:
            res['error']=type(exc).__name__
        return res
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic
    timer=monotonic();sheets={}
    with (OUT/'runtime.log').open('a',encoding='utf8') as log:
        def progress(x):
            print(x,file=log,flush=True);print(x,flush=True)
        progress(f'美国棕榈名称资料 0/{len(links)}')
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,f in enumerate(pool.map(read_sheet,sorted(links.items())),1):
                sheets[f['index_name']]=f
                for a in f['aliases']:lookup[norm(a)].add(f['index_name'])
                if i%12==0 or i==len(links):
                    dt=monotonic()-timer;progress(f'名称资料 {i}/{len(links)}，已用 {dt:.1f}s，预计剩余 {dt*(len(links)-i)/i:.1f}s')
    save(OUT/'sheets.json',sheets)
    original=read(nparks.OUT/'pair-witnesses.json')['options']
    options={(a['taxon'],norm(a['alias'])):a for a in original if lookup[norm(a['alias'])]=={a['taxon']}}
    count_before=len(options)
    lengths=old.native_lengths();rows=[]
    for n,c in records.items():
        sheet=sheets.get(n,{})
        offered={norm(a) for a in sheet.get('aliases',[])}
        eligible=[]
        if sheet.get('verified'):
            for alias in c['aliases']:
                key=norm(alias)
                if key in offered and old.identity_ok(alias,n) and lookup[key]=={n}:
                    eligible.append(alias)
                    options.setdefault((n,key),dict(taxon=n,genus=n.split()[0],colour=c['colour'],alias=alias,words=len(alias.split()),
                        latin=list(lengths(n,'latin')),common=list(lengths(alias,'common')),sources=[c['url'],sheet['url']]))
        rows.append(dict(taxon=n,colour=c['colour'],native_aliases=c['aliases'],us_sheet=sheet.get('url'),matched=eligible,
                         identity=sheet.get('verified'),reason='matched' if eligible else 'no eligible two-source name'))
    supplements={}
    for n,(url,regex) in SUPPLEMENTS.items():
        try:
            r=nparks.get(url);r.raise_for_status();body=nparks.clean(r.text)
            m=re.search(regex,body,re.I)
            supplements[n]=dict(url=r.url,sha256=nparks.hashlib.sha256(r.content).hexdigest(),
                                species_named=n.casefold() in body.casefold(),ripe_body=bool(m and n.casefold() in body.casefold()),
                                evidence=m[0] if m else None)
        except requests.RequestException as exc:
            supplements[n]=dict(url=url,ripe_body=False,reason=type(exc).__name__)
    edges={}
    for a,b in combinations(options.values(),2):
        if a['genus']!=b['genus'] and (a['colour']=='red')!=(b['colour']=='red') and all(a[k]==b[k] for k in ('words','latin','common')):
            edges.setdefault(tuple(sorted((a['genus'],b['genus']))),[]).append([a,b])
    g=nx.Graph();g.add_edges_from(sorted(edges))
    pairs=[edges[tuple(sorted(e))][0] for e in nx.max_weight_matching(g,maxcardinality=True)]
    sentinel=sheets['Adonidia merrillii']
    tech=bool(sentinel.get('verified') and {'christmas palm','manila palm'}<={norm(x) for x in sentinel['aliases']}
              and all(not f.get('error') for f in sheets.values()))
    save(OUT/'conclusion.json',dict(technical=tech,catalogue=len(links),intersect=len(set(links)&set(records)),
        accepted_profiles=sum(bool(f.get('verified')) for f in sheets.values()),source_options_before=len(original),retained=count_before,
        added=len(options)-count_before,options=len(options),edges=len(edges),disjoint=len(pairs),supplements=supplements,gpu_seconds=0))
    save(OUT/'pairs.json',dict(options=list(options.values()),edges=list(edges.values()),pairs=pairs))
    write_questions(OUT/'case_results.jsonl',rows);shutil.copyfile(nparks.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           'index.json':'reproducibility','sheets.json':'reproducibility','pairs.json':'derived','runtime.log':'log','registration.json':'reproducibility',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed' if tech else 'failed','成熟果色独立俗名与部位核对，技术门 '+str(tech))
    readback(center,OUT,RUN,rec)
    print('verified',rec['receipt_sha256'],read(OUT/'conclusion.json'),flush=True)


if __name__=='__main__':
    main()
