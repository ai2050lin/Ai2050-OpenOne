"""Look for genuinely unmeasured genera that can supply the missing strict fruit-colour pairs."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import re
import shutil
from time import monotonic
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED

import networkx as nx
from tokenizers import Tokenizer
import plant_fruit_name_signal as previous
import plant_fruit_name_material as materials
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
       file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

source=materials.sources
OUT=previous.OUT.parent/'fruit_family_pair_search_v1'
RUN='fruit-family-pair-search-v1'
METHOD='fruit-family-pair-search.v1'
# Prospective source lookups, no colour labels assigned to these names.
TARGETS="""Abrus precatorius;Adenanthera pavonina;Ormosia monosperma;Sophora secundiflora;Desmodium canadense;Lespedeza capitata;Dalea purpurea;Clitoria mariana;Glycyrrhiza glabra;Lathyrus latifolius;Pediomelum esculentum
Geum canadense;Waldsteinia fragarioides;Dryas octopetala;Agrimonia eupatoria;Sanguisorba minor;Alchemilla mollis;Neillia sinensis;Sorbaria sorbifolia;Exochorda racemosa;Kerria japonica;Rhodotypos scandens;Gillenia trifoliata;Aruncus dioicus
Pinellia ternata;Arisarum vulgare;Dracunculus vulgaris;Lysichiton americanus;Orontium aquaticum;Amorphophallus konjac;Peltandra virginica;Symplocarpus foetidus
Perilla frutescens;Leonurus cardiaca;Lycopus virginicus;Prunella vulgaris;Scutellaria lateriflora;Teucrium canadense;Pycnanthemum muticum;Melissa officinalis;Nepeta cataria;Lamium maculatum;Ajuga reptans;Callicarpa dichotoma
Ceanothus americanus;Hovenia dulcis;Ziziphus jujuba;Berchemia scandens;Alphitonia excelsa;Condalia hookeri;Sageretia thea
Cardiospermum halicacabum;Xanthoceras sorbifolium;Sapindus saponaria;Dimocarpus longan;Dodonaea viscosa;Ungnadia speciosa;Paullinia cupana
Disporum sessile;Prosartes lanuginosa;Streptopus amplexifolius;Medeola virginiana;Veratrum viride;Anticlea elegans;Helonias bullata;Chamaelirium luteum;Paris quadrifolia
Fontanesia phillyreoides;Forestiera acuminata;Osmanthus fragrans;Phillyrea latifolia;Chionanthus retusus;Strychnos nux-vomica;Humulus lupulus;Cannabis sativa;Trema orientale
Cuphea viscosissima;Decodon verticillatus;Ammannia coccinea;Heimia salicifolia;Lawsonia inermis;Trapa natans;Stewartia pseudocamellia"""
RULE='Source-only. Verify independent GBIF accepted identity and shared English alias plus NC State listed fruit colours. Use every corroborated cue-free unique alias among the assembled source pages. Require opposite red membership, same botanical family and reference count, equal prompt-token and whitespace-word counts in all four name/frame panels. Maximum number of disjoint genus pairs, counting each genus at most once. Distinguish two unmeasured genera from one prior held comparator. Require 12 pairs of entirely unmeasured genera BEFORE behavior testing. Sources do not establish human typicality or actual same answers. No model runs.'


def main():
    checked_dir(OUT,96*2**20,operation='补齐果色同科同长度的实物材料')
    checked_dir(OUT/'source',16*2**20,operation='植物公开事实字段')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    loc=read(previous.OUT/'run-location.json')
    work=Path(read(Path(loc['record'])/'review.json')['scratch'])
    parent=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    hashes={r['name']:r['sha256'] for r in parent['artifacts']}
    assert parent['readback_verified'] and parent['receipt_sha256']==read(previous.OUT/'readback.json')['receipt_sha256']
    for n in ('protocol.json','material.json','questions.jsonl'):
        if file_sha(work/n)!=hashes[n]: raise ValueError(n)
    mat=read(work/'material.json')
    known={**read(source.source.OUT/'plan.json')['analysis']['selection']['source_hashes'],
           **read(source.OUT/'protocol.json')['analysis']['selection']['source_files']}
    previous_records={}
    for folder in (source.source.OUT/'source',source.OUT/'source'):
        for path in sorted(folder.glob('*.json')):
            if path.name in known and file_sha(path)==known[path.name]:
                previous_records[path.name]=path
    if set(previous_records)!=set(known):raise ValueError('Incomplete source record set')
    targets=sorted({s.strip() for s in re.split('[;\n]',TARGETS) if s.strip()}-
                   {read(p)['taxon'] for p in previous_records.values()})
    old_ids=set(mat['excluded_genera'])|{r['genus'] for r in mat['held']+mat['fit']}
    targets=[s for s in targets if s.split()[0] not in old_ids]
    rule=dict(rule=RULE,public_queries=targets,existing_source_hashes=known,parent=parent['receipt_sha256'],
              source_parser=file_sha(Path(source.source.__file__)),stratifier=file_sha(Path(previous.__file__)))
    if not (OUT/'registration.json').exists():
        queries={}
        for k,v in [('method',METHOD),('q','果色'),('q','材料配对')]:
            h=cli.request('/runs?'+urlencode({k:v,'limit':100}))
            queries[v]=dict(total=h['total'],ids=[r['id'] for r in h['items']])
        if queries[METHOD]['total']:raise ValueError('Existing run; reconcile first')
        save(OUT/'centre-search.json',queries)
        plan=read(work/'protocol.json')
        plan.update(title='果色严格配对缺口的定向同科实物资料筛查',objective=RULE,criteria='12 entirely new disjoint genus pairs with exact four-panel match before behavior collection.',
                    principle='Exact genus graph matching after botanical verification and alignment with the existing four prompt templates.',
                    hypothesis='Additional unmeasured genera or corroborated aliases may supply missing opposite-red controls.',
                    alternatives='Sparse family and name-length strata; ambiguous common names; listed colours include maturation stages.',
                    analysis=dict(method_version=METHOD,selection=rule,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rule),
                                  required_artifact_roles=['questions','case_results','protocol','script','log','reproducibility','results']))
        validate_plan(plan);check=cli.preflight(plan)
        assert any(r['run_id']==loc['run_id'] and 'same_acquisition_key' in r['reasons'] for r in check['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','公开资料补齐同科异色配对，核对四种问法；无模型采集。',loc['run_id']))
    frozen=read(OUT/'protocol.json')['analysis']
    assert frozen['selection']==rule and frozen['code_sha256']==file_sha(Path(__file__))
    start=monotonic()
    with (OUT/'runtime.log').open('a',encoding='utf8') as log:
        def progress(n):
            elapsed=monotonic()-start
            msg=f'Public species {n}/{len(targets)}, {elapsed:.1f}s elapsed, ETA {elapsed*(len(targets)-n)/n:.1f}s' if n else f'Starting {len(targets)} public species'
            print(msg,file=log,flush=True);print(msg,flush=True)
        progress(0)
        dest=source.source.OUT
        try:
            source.source.OUT=OUT
            with ThreadPoolExecutor(max_workers=3) as pool:
                for i,_ in enumerate(pool.map(source.source.obtain,targets),1):
                    if i%8==0 or i==len(targets):progress(i)
        finally:source.source.OUT=dest
    gathered=[OUT/'source'/('-'.join(s.lower().split())+'.json') for s in targets]
    records=[read(p) for p in list(previous_records.values())+gathered]
    names=defaultdict(set)
    for r in records:
        for alias in r.get('aliases',[]):names[source.norm(alias)].add(r.get('page_name'))
    questions=lines(work/'questions.jsonl')
    templates={(q['mode'],q['frame']):q for q in questions}
    tok=Tokenizer.from_file(str(previous.MDL/'tokenizer.json'))
    assert file_sha(previous.MDL/'tokenizer.json')==read(work/'protocol.json')['acquisition']['tokenizer_sha256']
    def signature(alias,taxon):
        sizes=[]
        for mode in ('common','latin'):
            for frame in (0,1):
                q=templates[mode,frame]
                display=alias if mode=='common' else taxon
                old='\nPlant: '+q['display']+'.\n'
                assert q['actual_input'].count(old)==1
                text=q['actual_input'].replace(old,'\nPlant: '+display+'.\n')
                r=previous.name_sites(dict(display=display,actual_input=text,input_ids=tok.encode(text,add_special_tokens=False).ids),tok)
                sizes.append((len(r['span']),len(display.split())))
        return tuple(sizes)
    old={r['taxon']:r for r in mat['held']}
    opts=[]
    for r in records:
        taxon=r['taxon'];genus=taxon.split()[0];vals=r.get('fields',{}).get('Fruit Color',[])
        if (r['state']!='accepted' or not r.get('gbif_match',{}).get('family') or not vals or any(v not in source.MAPPING for v in vals)
                or source.LATIN.search(taxon.split()[1]) or (genus in old_ids and taxon not in old)):continue
        refs=sorted({source.MAPPING[v] for v in vals})
        if len(refs)>3:continue
        gbif_names={source.norm(n['name']) for n in r.get('english',[])}
        for alias in sorted(set(r.get('aliases',[]))):
            norm=source.norm(alias)
            if (norm not in gbif_names or len(names[norm])!=1 or source.DIRECT.search(norm) or 'cultivar' in norm or not re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",alias)
                or not set(norm.split()).isdisjoint(taxon.lower().split()) or (taxon in old and alias!=old[taxon]['alias'])):continue
            opts.append(dict(taxon=taxon,genus=genus,alias=alias,family=r['gbif_match']['family'],colors=refs,lengths=signature(alias,taxon),
                old=taxon in old,plant_url=r['resolved_page'],gbif_url=r['vernacular_url'],gbif=r['gbif_match']['usageKey']))
    groups=defaultdict(list)
    for r in opts:groups[r['family'],len(r['colors']),r['lengths']].append(r)
    edge_types={'new_new':{},'new_anchor':{}}
    for group in groups.values():
        for a,b in combinations(group,2):
            if a['genus']==b['genus'] or ('red' in a['colors'])==('red' in b['colors']) or (a['old'] and b['old']):continue
            kind='new_anchor' if a['old'] or b['old'] else 'new_new'
            pair=sorted((a,b),key=lambda r:r['genus'])
            edge_types[kind].setdefault(tuple(r['genus'] for r in pair),pair)
    report={}
    for kind,edges in edge_types.items():
        graph=nx.Graph();graph.add_edges_from(sorted(edges))
        matching=sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True))
        report[kind]=dict(candidate_genus_edges=len(edges),maximum=len(matching),pairs=[edges[e] for e in matching])
    summary=dict(public_new_species=len(targets),source_states=dict(Counter(r['state'] for r in records[-len(targets):])),
                 reused_sources=len(previous_records),eligible_new_genera=len({r['genus'] for r in opts if not r['old']}),pairs=report,
                 material_gate=report['new_new']['maximum']>=12,new_gpu_seconds=0)
    write_questions(OUT/'case_results.jsonl',opts);save(OUT/'conclusion.json',summary)
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    with ZipFile(OUT/'public-source-facts.zip','w',ZIP_DEFLATED) as z:
        for p in list(previous_records.values())+gathered:z.write(p,p.name)
    files={'protocol.json':'protocol','centre-search.json':'reproducibility','registration.json':'reproducibility','preflight.json':'reproducibility',
           'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','public-source-facts.zip':'reproducibility','runtime.log':'log'}
    for path in (Path(__file__),Path(source.source.__file__)):
        shutil.copyfile(path,OUT/path.name);files[path.name]='script' if path==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','逐属穷尽严格匹配并保留来源缺测。')
    readback(center,OUT,RUN,receipt)
    print('Pairs',[(k,v['maximum']) for k,v in report.items()],receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
