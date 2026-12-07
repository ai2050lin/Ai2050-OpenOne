"""Adjudicate the two final options in the pre-existing genus-disjoint ripe-fruit queue."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode

import palm_ripe_phrase_queue as queue
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
                                         read,readback,save,validate_plan,write_questions)

OUT=queue.OUT.parent/'palm_remaining_pair_adjudication_v1'
RUN='palm-remaining-pair-adjudication-v1'
METHOD='palm-remaining-pair-adjudication.v1'
WHITE='Thrinax excelsa'
RED='Veitchia arecina'
VARIABLE='Ravenea rivularis'
PALMS=queue.previous.PALMS
SMITH='https://repository.si.edu/server/api/core/bitstreams/07d718c0-deb0-490f-8bf1-0544ec70c43f/content'
MIRROR='https://botanicodesantiago.com/wp-content/uploads/2018/12/Catalogue-of-Seed-Plants-of-the-West-Indies-Pedro-Acevedo-Rodriguez.pdf'
FALLBACK='https://www-archiv.fdm.uni-hamburg.de/b-online/library/palms/thrinax_excelsa.htm'
SOURCES=[
    ('white_name',WHITE,SMITH,r'(?:common name.{0,15})?broad thatch\s*\(jamaica\)',110),
    ('white_repeat',WHITE,'https://idtools.org/palm_id/index.cfm?entityID=3250&packageID=1109',r'spherical and white when ripe',0),
    ('red_name',RED,'https://merwinconservancy.org/palms/featured-palm-vetchia-arecina/',r'also known as the montgomery palm',0),
    ('red_ripe',RED,'https://merwinconservancy.org/palms/featured-palm-vetchia-arecina/',r'fruits that turn red when ripe',0),
    ('red_repeat',RED,'https://mazharbotanicgarden.com/plants-collection/palms/EGY-MBG-000062',r'bright red when ripe',0),
    ('variable_name',VARIABLE,'https://www.jcu.edu.au/discover-nature-at-jcu/plants/plants-by-scientific-name2/ravenea-rivularis',r'majesty palm',0),
    ('variable_stage',VARIABLE,'https://plants.ces.ncsu.edu/plants/ravenea-rivularis/',r'mature to orange-red',0),
]
RULE=('Review both fixed edges remaining in the previous queue. Retain original vetted aliases, genus exposure, '
      'two-frame token counts and PalmTraits text. Require an exact accepted GBIF Arecaceae species and an '
      'independent attestation of each alias beside species identity. For white require species-specific '
      'ripe-body statement from IDtools plus PalmTraits, and independent Jamaican common name from the '
      'Smithsonian catalogue (same publication mirror allowed; independent archived Hamburg species entry if '
      'both copies unreadable). For Veitchia require explicit red-ripe statement and Montgomery alias on the '
      'Merwin collection plus red-ripe description in separate garden. For Ravenea retain James Cook account '
      'and NC State orange-red at maturity; such range fails strict singleton red. Count distinct genus pairs '
      'only once against existing six used genera. These named pairs are materials, not a test of model behaviour.')


def fetch(row):
    name,taxon,url,pattern,page=row
    result=dict(key=name,taxon=taxon,attempts=[],passed=False)
    routes=[(url,pattern,page)]
    if name=='white_name':
        routes += [(MIRROR,pattern,page),(FALLBACK,r'broad thatch',0)]
    for address,regex,pageno in routes:
        try:
            response=PALMS.get(address);response.raise_for_status()
            if pageno:
                import pypdf
                if not response.content.startswith(b'%PDF'):raise ValueError('Expected PDF')
                txt=pypdf.PdfReader(BytesIO(response.content)).pages[pageno-1].extract_text()
            else:txt=PALMS.clean(response.text)
            txt=' '.join(txt.split())
            m=re.search(regex,txt,re.I)
            # The two-column Smithsonian catalogue must name the exact taxon in this page's source.
            if not m or taxon.casefold() not in txt.casefold():raise ValueError('Taxon or evidence not on this page')
            result.update(passed=True,url=response.url,page=pageno or None,evidence=m[0],sha256=sha256(response.content).hexdigest())
            break
        except Exception as exc:result['attempts'].append(dict(url=address,error=type(exc).__name__))
    return result


def main():
    checked_dir(OUT,96*2**20,operation='复核最后两对棕榈实物')
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    prove=PALMS.parent.prev.verify
    parent=prove(cli,queue.OUT,queue.RUN,['conclusion.json','candidate-pairs.json','case_results.jsonl','questions.jsonl','protocol.json'])
    pairs=read(queue.OUT/'candidate-pairs.json')['pairs']
    assert {frozenset(x['taxon'] for x in p) for p in pairs}=={frozenset([WHITE,RED]),frozenset([WHITE,VARIABLE])}
    spec=dict(rule=RULE,source=parent,witnesses=SOURCES,white_name_fallbacks=[MIRROR,FALLBACK])
    if not (OUT/'registration.json').exists():
        search={}
        for key,term in [('method',METHOD),('method',queue.METHOD),('q','成熟果体')]:
            r=cli.request('/runs?'+urlencode({key:term,'limit':100}))
            search[term]=dict(total=r['total'],ids=[v['id'] for v in r['items']])
        assert search[METHOD]['total']==0
        save(OUT/'centre-search.json',search)
        plan=read(queue.OUT/'protocol.json')
        plan.update(title='剩余两对棕榈的逐物实证与严格材料计数',objective=RULE,criteria=RULE,
            hypothesis='At least one of two remaining matched forms can be independently verified.',
            principle='Join species-level ripe-body and vernacular sources to a previously frozen, length-matched pair.',
            alternatives='Different organ, broad mature shade, unstable scientific identity or ambiguous name.',
            analysis=dict(method_version=METHOD,selection=spec,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(spec),
                          required_artifact_roles=['protocol','questions','results','case_results','log','script','reproducibility']))
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(v['run_id']==queue.RUN and 'same_acquisition_key' in v['reasons'] for v in pf['matches'])
        save(OUT/'preflight.json',pf);save(OUT/'protocol.json',plan)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','独立核实两对剩余候选的实物色和学俗名。',queue.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    with ThreadPoolExecutor(max_workers=3) as pool:witness=list(pool.map(fetch,SOURCES))
    ids={}
    for taxon in [RED,WHITE,VARIABLE]:
        res=PALMS.get('https://api.gbif.org/v1/species/match',dict(name=taxon,kingdom='Plantae',strict='true')).json()
        ids[taxon]={k:res.get(k) for k in ('usageKey','canonicalName','genus','family','rank','status','matchType')}
    flags={v['key']:v['passed'] for v in witness}
    lengths=PALMS.parent.old.native_lengths()
    def identity(taxon):
        d=ids[taxon]
        return (d['canonicalName'],d['family'],d['rank'],d['status'],d['matchType'])==(taxon,'Arecaceae','SPECIES','ACCEPTED','EXACT')
    entries=[]
    for a,b in pairs:
        duo={v['taxon'] for v in (a,b)}
        geo=all(list(lengths(v['taxon'],'latin'))==v['latin'] and list(lengths(v['alias'],'common'))==v['common'] for v in (a,b))
        geo=geo and all(a[k]==b[k] for k in ('words','latin','common'))
        usable=(geo and all(map(identity,duo)) and all(flags[k] for k in ['white_name','white_repeat','red_name','red_ripe','red_repeat']) and RED in duo)
        reason='singleton mature red and white verified' if usable else ('documented orange-red mature fruit' if VARIABLE in duo and flags['variable_stage'] else 'incomplete primary source or identity check')
        entries.append(dict(pair=[a,b],lengths_passed=geo,eligible=usable,reason=reason))
    was=read(queue.OUT/'conclusion.json')['strict_verified']
    save(OUT/'conclusion.json',dict(pairs=entries,identities=ids,source_checks=flags,previous=was,strict_total=was+sum(e['eligible'] for e in entries),
                                  required=12,new_gpu_seconds=0))
    write_questions(OUT/'case_results.jsonl',witness)
    shutil.copyfile(queue.OUT/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('Two frozen pairs checked against vernacular and ripe body sources.\n',encoding='utf8')
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'runtime.log':'log','registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','严格果体材料与未过门原文。')
    readback(center,OUT,RUN,rec);print(flags,read(OUT/'conclusion.json')['strict_total'],flush=True)


if __name__=='__main__':main()
