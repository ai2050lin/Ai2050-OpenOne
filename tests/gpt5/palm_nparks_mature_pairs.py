"""Audit the NParks mature-fruit field against the unopened-material palm shortlist."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from itertools import combinations
from pathlib import Path
import hashlib
import json
import re
import shutil
from time import monotonic
from urllib.parse import urljoin

import networkx as nx
import requests
import palm_ripe_source_capacity as parent
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    read, readback, save, validate_plan, write_questions,
)

EARLIER = parent.OUT.parent / 'palm_nparks_mature_v1'
OUT = parent.OUT.parent / 'palm_nparks_mature_v2'
METHOD = 'palm-nparks-ripe-pairs.v2'
RUN = 'palm-nparks-ripe-pairs-v2'
ROOT = 'https://www.nparks.gov.sg'
API = ROOT + '/api/FFWApi/GetSpecies'
RULE = ('Reuse the 1055 PalmTraits candidates and original exposure filters. Search every public '
        'NParks page for Arecaceae and palm (20 results/page, 25-page cap/query). Join exact species '
        'only. Require NParks Arecaceae and singleton Mature Fruit Colour(s) matching PalmTraits. '
        'Require exact accepted GBIF species and a colour-free, non-Latin English alias attested '
        'on NParks and in an identifiable independent GBIF vernacular source (exclude unspecified, '
        'NParks and aggregate-only Catalogue of Life or EOL). Check alias ambiguity across the index, '
        'all fetched profiles and archived NC State directory. Match distinct genera within family, '
        'opposite red membership, name words and native tokens in both frames and name modes. '
        'List disjoint pairs with direct organ/stage and species-alias evidence for human inspection. '
        'Opposite singleton reference colours are botanical labels only. No forward pass, lockbox or '
        'study of human colour naming. Missing references and contradictory evidence remain pending.')
SIMPLE_NAME = re.compile(r'^([A-Z][a-z]+ [a-z][a-z-]*)(?:\s+(.*))?$')


def clean(value):
    return ' '.join(unescape(re.sub(r'<[^>]+>', ' ', value)).split())


def canonical(value):
    value = clean(value)
    m = SIMPLE_NAME.fullmatch(value)
    if not m or re.search(r"['‘’×]|\b(?:var|subsp|cv|forma)\.", value):
        return None
    if m[2] and not re.match(r'[(A-ZÀ-Þ]', m[2]):
        return None
    return m[1]


def get(url, params=None):
    return parent.old.bot.source.request(url, params)


def index():
    cards, pages, issues = {}, [], []
    for term in ('Arecaceae', 'palm'):
        seen = set()
        for page in range(1, 26):
            r = get(API, dict(category='flora', productTerm=term, itemsRequested=20, page=page,
                              tags='', sort='', imageTag=''))
            r.raise_for_status()
            data = r.json()
            rows, count = data['species'], int(data['count'])
            urls = [x['link'].lower() for x in rows]
            pages.append(dict(url=r.url, page=page, query=term, total=count, size=len(rows),
                              sha256=hashlib.sha256(r.content).hexdigest(), links=urls))
            if rows and set(urls).issubset(seen):
                issues.append([term, page, 'repeated page'])
                break
            seen.update(urls)
            for item, link in zip(rows, urls):
                if not re.fullmatch(r'/florafaunaweb/flora/(?:\d+/)+\d+', link):
                    continue
                cards[link] = dict(taxon=canonical(item['name']), display=clean(item['name']),
                                   aliases=[a.strip() for a in clean(item.get('commonName') or '').split(',') if a.strip()])
            if page * 20 >= count:
                break
            if not rows or page == 25:
                issues.append([term, page, 'incomplete scan'])
                break
    return dict(cards=cards, pages=pages, issues=issues)


def fields_of(page):
    fields = {}
    for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>', page, re.I | re.S):
        cells = re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>', row, re.I | re.S)
        if len(cells) == 2:
            name, value = clean(cells[0]).strip(':').casefold(), clean(cells[1])
            if value:
                if name in fields and fields[name] != value:
                    fields[name] += ' | ' + value
                else:
                    fields[name] = value
    title = re.search(r'<h1\b[^>]*>(.*?)</h1>', page, re.I | re.S)
    return clean(title[1]) if title else None, fields


def independent(source):
    excluded = ('singapore', 'nparks', 'national parks board', 'catalogue of life', 'encyclopedia of life')
    return bool(source and source.strip() and source.lower() not in ('gbif', 'eol', 'unknown')
                and not any(t in source.lower() for t in excluded))


def detail(item):
    link, taxon, hue = item
    path = OUT / 'source' / (link.rsplit('/', 1)[-1] + '.json')
    if path.exists():
        return read(path)
    record = dict(taxon=taxon, url=urljoin(ROOT, link), colour=hue, accessed=datetime.now(timezone.utc).isoformat())
    try:
        r = get(record['url'])
        r.raise_for_status()
        title, fields = fields_of(r.content.decode('utf8'))
        aliases = [a.strip() for a in fields.get('common name', '').split(',') if a.strip()]
        mature = fields.get('mature fruit colour(s)', '').strip()
        record.update(title=title, family=fields.get('family name'), aliases=aliases, mature=mature,
                      page_sha256=hashlib.sha256(r.content).hexdigest(), morphology_keys=[
                          k for k in fields if 'morphology' in k or k in ('fruit', 'fruits')])
        if title != taxon or not re.match(r'^Arecaceae\b', record['family'] or ''):
            record['status'] = 'profile identity or family mismatch'
        elif not mature:
            record['status'] = 'mature fruit field absent'
        elif mature.lower().replace('grey','gray') != hue:
            record['status'] = 'mature hue differs or is not singleton'
        else:
            api = 'https://api.gbif.org/v1/species/'
            match = get(api+'match', dict(name=taxon, kingdom='Plantae', strict='true')).json()
            record['gbif'] = {k:match.get(k) for k in ('matchType','canonicalName','rank','family','status','usageKey')}
            if not (match.get('matchType')=='EXACT' and match.get('rank')=='SPECIES' and
                    match.get('family')=='Arecaceae' and match.get('status')=='ACCEPTED' and match.get('canonicalName')==taxon):
                record['status'] = 'GBIF identity not exact accepted'
            else:
                record['vernacular_url'] = api + str(match['usageKey']) + '/vernacularNames'
                vern = get(record['vernacular_url'], dict(limit=1000)).json()
                record['english'] = [dict(name=x['vernacularName'],source=x.get('source')) for x in vern['results']
                                     if x.get('language') in ('eng','en') and x.get('vernacularName')]
                record['status'] = 'name evidence collected' if vern.get('endOfRecords') else 'vernacular index incomplete'
    except (requests.RequestException, ValueError, KeyError) as exc:
        record.update(status='source unavailable', error=type(exc).__name__)
    save(path,record)
    return record


def evaluate(shortlist, directory, facts):
    ambiguity = defaultdict(set)
    norm = parent.old.bot.norm
    for c in directory['cards'].values():
        for a in c['aliases']:
            ambiguity[norm(a)].add(c['taxon'] or c['display'])
    for n,c in read(parent.prev.OUT/'directory.json')['cards'].items():
        for a in c['aliases']:
            ambiguity[norm(a)].add(n)
    for f in facts:
        for a in f.get('aliases', []):
            ambiguity[norm(a)].add(f['title'] or f['taxon'])
    lengths = parent.old.native_lengths()
    options = []
    for f in facts:
        if f['status'] != 'name evidence collected':
            continue
        for alias in sorted(set(f['aliases'])):
            sources = sorted({a['source'] for a in f['english']
                              if independent(a['source']) and norm(a['name'])==norm(alias)})
            if sources and parent.old.identity_ok(alias,f['taxon']) and ambiguity[norm(alias)]=={f['taxon']}:
                options.append(dict(taxon=f['taxon'], genus=f['taxon'].split()[0], colour=f['colour'], alias=alias,
                                    latin=shortlist[f['taxon']]['latin_tokens'], common=list(lengths(alias,'common')),
                                    words=len(alias.split()), sources=sources, page=f['url'], gbif=f['vernacular_url']))
        if not any(o['page']==f['url'] for o in options):
            f['status']='no independent unambiguous usable English alias'
    edges={}
    for a,b in combinations(options,2):
        if a['genus']==b['genus'] or (a['colour']=='red')==(b['colour']=='red'):
            continue
        if all(a[k]==b[k] for k in ('latin','common','words')):
            edges.setdefault(tuple(sorted([a['genus'],b['genus']])),[]).append([a,b])
    graph=nx.Graph()
    graph.add_edges_from(sorted(edges))
    pairs=[edges[tuple(sorted(e))][0] for e in sorted(tuple(sorted(e)) for e in nx.max_weight_matching(graph,maxcardinality=True))]
    return options, edges, pairs


def main():
    checked_dir(OUT/'source',96*2**20,operation='成熟果色与名称独立资料')
    cli, center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    origin=parent.prev.verify(cli,parent.OUT,parent.RUN,['case_results.jsonl','source-identity.json','protocol.json','questions.jsonl'])
    directory_receipt=parent.prev.verify(cli,parent.prev.OUT,parent.prev.RUN,['directory.json'])
    prior=parent.prev.verify(cli,EARLIER,'palm-nparks-ripe-pairs-v1',['index.json','case_results.jsonl','conclusion.json'])
    check_html='<h1>Adonidia merrillii</h1><tr><td>Family Name:</td><td>Arecaceae (Palmae)</td></tr><tr><td>Family Name</td><td></td></tr>'
    assert fields_of(check_html)==('Adonidia merrillii',{'family name':'Arecaceae (Palmae)'})
    selection=dict(rule=RULE, original=origin, alias_index=directory_receipt, parser_correction=prior,
                   technical='Preserve nonempty duplicate fields and flag conflicting nonempty values. Reuse identical index. Require Adonidia merrillii Arecaceae, singleton red and independent Christmas palm/Manila palm source; at least 90% pages have matching titles and a nonempty family. Fail technical audit otherwise.',
                   sources=[API,'https://api.gbif.org/v1/species/'])
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(parent.OUT/'protocol.json')
        p.update(title='新加坡植物园成熟果色与双名称的独立材料核验',objective=RULE,
                 hypothesis='Directly recorded mature fruit colour and corroborated names may fill same-family colour controls.',
                 criteria='Match four panels, retain all mismatches, require twelve disjoint anatomically verified pairs before a behavioral run.',
                 analysis=dict(method_version=METHOD, selection=selection, code_sha256=file_sha(Path(__file__)),
                               scoring_sha256=digest(selection),required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(p)
        check=cli.preflight(p)
        assert any(m['run_id']=='palm-nparks-ripe-pairs-v1' and 'same_acquisition_key' in m['reasons'] for m in check['matches'])
        save(OUT/'protocol.json',p)
        save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','修复重复空科名覆盖原值；原地复用目录、材料和原门槛。','palm-nparks-ripe-pairs-v1'))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    timer=monotonic()
    with (OUT/'runtime.log').open('a', encoding='utf8') as log:
        def progress(value):
            print(value,file=log,flush=True)
            print(value,flush=True)
        progress('开始核验资料目录，GPU 用时 0。')
        if not (OUT/'index.json').is_file():
            shutil.copyfile(EARLIER/'index.json',OUT/'index.json')
        directory=read(OUT/'index.json')
        shortlist={r['taxon']:r for r in parent.lines(parent.OUT/'case_results.jsonl')}
        work=[(k,c['taxon'],shortlist[c['taxon']]['colour']) for k,c in sorted(directory['cards'].items()) if c['taxon'] in shortlist]
        progress(f'公开档案 0/{len(work)}')
        facts=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,f in enumerate(pool.map(detail,work),1):
                facts.append(f)
                if i==1 or i%10==0 or i==len(work):
                    dt=monotonic()-timer
                    progress(f'档案 {i}/{len(work)}，已用 {dt:.0f}s，预计剩余 {dt*(len(work)-i)/i:.0f}s')
    options,edges,pairs=evaluate(shortlist,directory,facts)
    sentinel = next(f for f in facts if f['taxon']=='Adonidia merrillii')
    identified = sum(bool(f.get('family')) and f.get('title')==f['taxon'] for f in facts)
    technical = bool(identified>=.9*len(facts) and sentinel.get('family','').startswith('Arecaceae')
                     and sentinel.get('mature')=='Red' and any(a['name'].lower() in ('christmas palm','manila palm')
                     and independent(a['source']) for a in sentinel.get('english',[])))
    write_questions(OUT/'case_results.jsonl',facts)
    save(OUT/'pair-witnesses.json',dict(options=options, edges=list(edges.values()), maximum_pairs=pairs))
    save(OUT/'conclusion.json',dict(source='NParks Mature Fruit Colour(s) + PalmTraits + GBIF',
         original_candidates=len(shortlist),index_pages=len(directory['pages']),index_issues=directory['issues'],
         profile_count=len(directory['cards']),examined=len(facts),species=len({r['taxon'] for r in facts}),
         technical_gate=technical,profile_identity_fields=identified,outcomes=dict(Counter(r['status'] for r in facts)),species_with_alias=len({o['taxon'] for o in options}),
         aliases=len(options),eligible_genus_edges=len(edges),disjoint_pairs_to_audit=len(pairs),
         rule='Candidate pairs must still pass fruit-body and independent reference review.',gpu_seconds=0))
    shutil.copyfile(parent.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'pair-witnesses.json':'derived','protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script',
           'index.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json','completed' if technical else 'failed','成熟果色、分类与别名匹配的逐物种审计；技术门 '+str(technical))
    readback(center,OUT,RUN,receipt)
    print('verified',receipt['receipt_sha256'],read(OUT/'conclusion.json'),flush=True)


if __name__ == '__main__':
    main()
