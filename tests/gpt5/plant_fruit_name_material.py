"""Freeze a fruit-only panel from existing independently recorded names and botanical facts."""
from collections import Counter, defaultdict
from pathlib import Path
import re
from urllib.parse import urlencode

import plant_organ_crossed_sources as sources
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,save
from white_source_shape_field_preflight import lines

OUT=sources.OUT.parent/'plant_fruit_name_signal_v1'
METHOD='qwen14-fruit-name-prequery-held-genera.v1'
HERE=Path(__file__).resolve().parent


def prepare():
    checked_dir(OUT,2**30,operation='果色物名位置确认')
    client=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    matches={}
    for k,v in [('method',METHOD),('q','花果'),('q','果色'),('q','物名'),('q','对象词段')]:
        res=client.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=res['total'],items=[r['id'] for r in res['items']])
    if matches[METHOD]['total']:
        raise ValueError('A matching run exists')
    parent=read(sources.OUT/'readback.json')
    live=client.request('/runs/'+parent['run_id']+'/receipt?verify=true')
    folder=Path(read(sources.OUT/'run-location.json')['record'])
    work=Path(read(folder/'review.json')['scratch'])
    hashes={r['name']:r['sha256'] for r in live['artifacts']}
    for name in ('questions.jsonl','case_results.jsonl','answer-readouts.npz','material.json','source-facts.zip','protocol.json'):
        if file_sha(work/name)!=hashes[name] or not live['readback_verified'] or live['receipt_sha256']!=parent['receipt_sha256']:
            raise ValueError('Stale private archive')
    # Conservatively exclude target AND distractor genera from the historical paired-organ designs.
    excluded={q['genus'] for q in lines(sources.layers.OUT.parent/'plant_part_color_material_v1/questions.jsonl')}
    for q in lines(sources.source.OUT/'panel.jsonl'):
        excluded.update([q['genus'],q['foil']['genus']])
    fit=read(work/'material.json')['roster']
    excluded.update(r['genus'] for r in fit)
    old_plan=read(sources.source.OUT/'plan.json')
    oldfacts=old_plan['analysis']['selection']['source_hashes']
    recentfacts=read(work/'protocol.json')['analysis']['selection']['source_files']
    records=[]
    for folder,manifest in [(sources.source.OUT,oldfacts),(sources.OUT,recentfacts)]:
        for name,sha in manifest.items():
            f=folder/'source'/name
            if file_sha(f)!=sha:
                raise ValueError('Historical source fields changed')
            records.append((read(f),f,sha))
    oldid=read(sources.source.OUT/'closeout.json')['run']
    oldreceipt=client.request('/runs/'+oldid+'/receipt?verify=true')
    files={r['name']:r['sha256'] for r in oldreceipt['artifacts']}
    if not oldreceipt['readback_verified'] or files['protocol.json']!=file_sha(sources.source.OUT/'plan.json'):
        raise ValueError('Old botanical sources not bound to center')
    alias_map=defaultdict(set)
    for r,_,_ in records:
        for a in r.get('aliases',[]):
            alias_map[sources.norm(a)].add(r.get('page_name'))
    viable=[]
    reasons=Counter()
    for r,path,sha in records:
        genus=r['taxon'].split()[0]
        vals=r.get('fields',{}).get('Fruit Color',[])
        names=[]
        for a in r.get('aliases',[]):
            norm=sources.norm(a)
            support=sum(sources.norm(z['name'])==norm for z in r.get('english',[]))
            if (support and re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",a) and not sources.DIRECT.search(norm)
                    and set(norm.split()).isdisjoint(r['taxon'].lower().split()) and len(alias_map[norm])==1 and 'cultivar' not in norm):
                names.append((-support,len(a),a))
        if genus in excluded: reason='previous flower/fruit target or foil genus'
        elif r['state']!='accepted' or not r.get('gbif_match',{}).get('family'): reason='missing accepted identity'
        elif sources.LATIN.search(r['taxon'].split()[1]) or not names: reason='name cue or missing corroborated unique English alias'
        elif not vals or any(x not in sources.MAPPING for x in vals) or len({sources.MAPPING[x] for x in vals})>3: reason='missing or broad fruit colour evidence'
        else:
            viable.append(dict(taxon=r['taxon'],genus=genus,alias=min(names)[2],family=r['gbif_match']['family'],gbif=r['gbif_match']['usageKey'],
                url=r['resolved_page'],gbif_url=r['vernacular_url'],colors={'fruit':sorted({sources.MAPPING[x] for x in vals})},
                source=str(path.relative_to(HERE.parent.parent)),source_sha=sha,raw_fruit=vals))
            continue
        reasons[reason]+=1
    gens={}
    for r in sorted(viable,key=lambda q:digest('fruit-name-prequery-20261202|'+q['taxon'])):
        gens.setdefault(r['genus'],r)
    selected=list(gens.values())[:48]
    out=dict(considered=len(records),excluded_genera=sorted(excluded),exclusions=dict(reasons),eligible_species=len(viable),
        eligible_genera=len(gens),held=selected,fit=fit,minimum=24,cap=48,method=METHOD,
        material_rule='Fruit only, any 1-3 independently listed colors. Flower properties irrelevant. Deterministic one taxon per genus, before new model data. Source pages had been screened; no earlier measured target or foil genus from the historical paired-organ tasks. Novelty not claimed for other projects or pretraining.',
        source_protocol_sha=files['protocol.json'],sources=[oldid,parent['run_id']],parent_sha=live['receipt_sha256'])
    save(OUT/'centre-search.json',matches)
    save(OUT/'material.json',out)
    print('Prior records',len(records),'eligible genera',len(gens),'selected',len(selected),flush=True)


if __name__=='__main__':
    prepare()
