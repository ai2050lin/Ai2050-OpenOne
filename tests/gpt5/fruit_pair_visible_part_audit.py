"""Check what fruit-colour fields actually describe on the selected maximum matching."""
from itertools import combinations
from pathlib import Path
import hashlib
import re
import shutil
from urllib.parse import urlencode
import networkx as nx
import fruit_directory_completion as inventory
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
                                         read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=inventory.OUT.parent/'fruit_pair_visible_part_audit_v1'
METHOD='fruit-visible-part-source-audit.v1'
RUN='fruit-visible-part-source-audit-v1'
RULE='Post-hoc source review of both material pairs selected by the exact maximum matching. Independently recompute the raw graph; these four species receive an extra mature-visible-fruit-body audit. Read structured NC State Fruit Description and corroborating grower, university or public-agency description. Separate fruit body from attached styles, leaves and surrounding structures. Mixed or intermediate hues are retained as such. An unverified, ambiguous or appendage-only colour cannot count as a distinctive mature fruit-body reference. Other pairs were not individually audited; report a lower and graph-theoretic upper bound, not a blanket conclusion about all plants. Stop before behavioral collection.'
SOURCES={
 'Crataegus aestivalis':('https://edis.ifas.ufl.edu/publication/ST209',
     [('fruit_color',['fruit color: red'])],'red_mature_body',['red fruit','ripen']),
 'Pseudocydonia sinensis':('https://taes.tennessee.edu/recs/forestry/plants-quince.htm',
     [('yellow_fruit',['yellow pome','yellow fruit','yellow-green']),('maturity',['ripen','matur'])],'yellow_mature_body',['citron yellow fruit','ripen']),
 'Cercocarpus montanus':('https://dendro.cnre.vt.edu/dendrology/syllabus/factsheet.cfm?ID=433',
     [('achene',['achene']),('appendage',['feathery tail','feathery style'])],'appendage_only',['achene','silvery-white feathery tails']),
 'Rubus phoenicolasius':('https://dnr.wisconsin.gov/topic/Invasives/fact/Wineberry',
     [('ripe',['until ripe']),('fruit_colour',['orange-red raspberry','orange-red fruit'])],'orange_red_mature_body',['ripe'])}


def inspect(taxon,entry):
    parser=inventory.parent.bot.source
    page=parser.request(entry['page']);page.raise_for_status()
    html=page.content.decode('utf8',errors='replace')
    part=re.search(r'<dt>\s*Fruit Description:\s*</dt>(.*?)(?:<dt>|</dl>)',html,re.S)
    desc=parser.strip(part[1]).lower() if part else ''
    url,groups,tag,required=SOURCES[taxon]
    first=all(k in desc for k in required)
    other=dict(url=url)
    try:
        resp=parser.request(url);resp.raise_for_status()
        plain=parser.strip(re.sub(r'<(?:script|style)\b[^>]*>.*?</(?:script|style)>',' ',resp.text,flags=re.I|re.S)).lower()
        # Normalize punctuation-adjacent spacing from the original HTML tags.
        plain=re.sub(r'\s*:\s*',': ',plain)
        matches={k:next((v for v in vals if v in plain),None) for k,vals in groups}
        other.update(final_url=resp.url,sha256=hashlib.sha256(resp.content).hexdigest(),http_status=resp.status_code,phrases=matches)
        support=all(matches.values())
    except Exception as exc:
        other['missing']=str(exc);support=False
    return dict(taxon=taxon,listed=entry['colors'],common=entry['alias'],source_url=page.url,source_sha256=hashlib.sha256(page.content).hexdigest(),
        ncstate_descriptor_match=first,checked_descriptor_phrases=required,corroboration=other,review=tag,
        ripe_body_supported=bool(first and support and tag!='appendage_only'),appendage_conflict=bool(first and tag=='appendage_only'))


def main():
    checked_dir(OUT,16*2**20,operation='对照果色来源部位和成熟期')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    h=inventory.verify(cli,inventory.OUT,inventory.RUN,['conclusion.json','case_results.jsonl','questions.jsonl','protocol.json'])
    rule=dict(rule=RULE,parent=h,source_review=SOURCES)
    if not (OUT/'registration.json').exists():
        history={}
        for k,v in [('method',METHOD),('q','成熟果实'),('q','果色')]:
            r=cli.request('/runs?'+urlencode({k:v,'limit':100}));history[v]=dict(total=r['total'],ids=[x['id'] for x in r['items']])
        if history[METHOD]['total']:raise ValueError('Existing review')
        save(OUT/'centre-search.json',history)
        p=read(inventory.OUT/'protocol.json')
        p.update(title='严格果色配对的成熟阶段与实际着色部位核查',objective=RULE,principle='Check the referent in original attributed descriptions for the two selected pairs.',
            hypothesis='A categorical Fruit Color field can describe an appendage instead of the body of a mature fruit.',criteria='Report selected independently supported fruit-body pairs and conservative bounds on the full existing graph.',
            alternatives='Sources can differ in describing colour names, composite hues or maturation stages.',
            analysis=dict(method_version=METHOD,selection=rule,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rule),required_artifact_roles=['questions','case_results','protocol','results','script','reproducibility','log']))
        validate_plan(p);chk=cli.preflight(p)
        assert any(m['run_id']==inventory.RUN and 'same_acquisition_key' in m['reasons'] for m in chk['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',chk)
        save(OUT/'registration.json',cli.start(chk,RUN,'analysis_only','复核独立配对中资料指向的实际部位及成熟阶段，保留原材料容量。',inventory.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    best=read(inventory.OUT/'conclusion.json')
    assert {r['taxon'] for pair in best['pairs'] for r in pair}==set(SOURCES)
    reviewed={r['taxon']:inspect(r['taxon'],r) for pair in best['pairs'] for r in pair}
    write_questions(OUT/'case_results.jsonl',list(reviewed.values()))
    lower=sum(all(reviewed[r['taxon']]['ripe_body_supported'] for r in pair) for pair in best['pairs'])
    opts=lines(inventory.OUT/'case_results.jsonl');full=nx.Graph();upper=nx.Graph()
    for a,b in combinations(opts,2):
        if a['genus']==b['genus'] or a['family']!=b['family'] or a['words']!=b['words'] or a['lengths']!=b['lengths']:continue
        if len(a['colors'])!=len(b['colors']) or ('red' in a['colors'])==('red' in b['colors']):continue
        edge=[a['genus'],b['genus']];full.add_edge(*edge)
        if not any(reviewed.get(r['taxon'],{}).get('appendage_conflict') for r in (a,b)):upper.add_edge(*edge)
    raw=len(nx.max_weight_matching(full,maxcardinality=True))
    bound=len(nx.max_weight_matching(upper,maxcardinality=True))
    assert lower<=bound<=raw==best['max_pairs']
    save(OUT/'conclusion.json',dict(original_pairs=raw,raw_genus_edges=full.number_of_edges(),edges_after_appendage_check=upper.number_of_edges(),
        individually_supported_lower=lower,genus_graph_upper=bound,listed_body_ambiguity=[t for t,v in reviewed.items() if v['appendage_conflict']],
        missing_secondary=[t for t,v in reviewed.items() if v['corroboration'].get('missing') or not all(v['corroboration'].get('phrases',{}).values())],
        new_gpu_seconds=0))
    (OUT/'runtime.log').write_text('Reviewed four selected species and recomputed graph bounds. Scientific reviewer annotation on open material.\n',encoding='utf8')
    shutil.copyfile(__file__,OUT/Path(__file__).name);shutil.copyfile(inventory.OUT/'questions.jsonl',OUT/'questions.jsonl')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','runtime.log':'log',Path(__file__).name:'script',
           'preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','对彩色附属结构与果实本体分别记账。')
    readback(center,OUT,RUN,rec);print('Verified',rec['receipt_sha256'],read(OUT/'conclusion.json'))


if __name__=='__main__':main()
