"""Check one outstanding red/white same-family pair with independently attested ripe bodies and names."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
import requests

import palm_unmatched_sources as predecessor
from green_source_shape_technical import (
    CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,
    readback,save,validate_plan,write_questions,
)

OUT=predecessor.OUT.parent/'palm_howea_thrinax_evidence_v1'
RUN='palm-howea-thrinax-evidence-v1'
METHOD='palm-howea-thrinax-evidence.v1'
PALMS=predecessor.palms
FOCAL=[('Howea forsteriana','forster sentry palm','red'),('Thrinax radiata','silk-top thatch palm','white')]
SOURCES=[
    ('howea_stage',0,'https://www.environment.nsw.gov.au/sites/default/files/lord-howe-island-biodiversity-management-plan-flora-appendix-070469.pdf',r'fruit are red when ripe',True),
    ('howea_name',0,'https://plants.ces.ncsu.edu/plants/howea-forsteriana/',r'forster sentry palm',False),
    ('howea_ripe_range',0,'https://idtools.org/palm_id/index.cfm?entityID=3217&packageID=1109',r'red or maroon when ripe',False),
    ('howea_range',0,'https://hortflora.rbg.vic.gov.au/taxon/adad49c0-5340-11e7-b82b-005056b0018f',r'brownish-red to red',False),
    ('thrinax_stage',1,'https://www.fnai.org/PDFs/FieldGuides/Thrinax_radiata.pdf',r'green then white at maturity',True),
    ('thrinax_name',1,'https://www.pslbg.org/florida-thatch-palm/',r'silk-top thatch palm',False),
    ('thrinax_second_stage',1,'https://www.pslbg.org/florida-thatch-palm/',r'green ripening to white',False),
]
RULE=('Check only two still-unreviewed, two previously unused genera of the 44 species from the previous '
      'intersection. Carry over PalmTraits singleton primary hue, pre-study genus exclusion and alias ambiguity '
      'across archived public directories. Require exact accepted GBIF species, both native length frames and '
      'mode counts equal and same number of alias words. Verify selected aliases both in the archived IDtools entries '
      'and independent institution pages. For the mature fruit body require species-specific NSW Lord Howe flora '
      'and FNAI field guide, and retain the two alternative shade reports for Howea. The targeted contrast is '
      'red-family vs white; do not claim exact single shade. Red to maroon or reddish-brown wording is recorded '
      'as variation; any independent explicit non-red mature basic hue such as orange, or missing primary '
      'evidence, leaves strict singleton-red status pending. Record strict exact-basic colour capacity separately '
      'from broadly red/white material. No silent mapping for the strict panel. No model outcomes or GPU.')


def witness(spec):
    key,j,url,pattern,is_pdf=spec
    taxon=FOCAL[j][0]
    row=dict(key=key,taxon=taxon,url=url,verified=False)
    try:
        response=PALMS.get(url)
        response.raise_for_status()
        row.update(url_final=response.url,sha256=sha256(response.content).hexdigest())
        if is_pdf:
            import pypdf
            assert response.content.startswith(b'%PDF')
            pages=(p.extract_text() for p in pypdf.PdfReader(BytesIO(response.content)).pages)
        else:
            pages=[PALMS.clean(response.text)]
        for page,raw in enumerate(pages,1):
            text=' '.join((raw or '').replace('\xad','').replace('‐','-').split())
            match=re.search(pattern,text,re.I)
            if taxon.lower() in text.lower() and match:
                row.update(verified=True,page=page if is_pdf else None,evidence=match[0])
                break
    except (requests.RequestException,AssertionError,ValueError,OSError) as exc:
        row['error']=str(exc)[:180]
    return row


def main():
    checked_dir(OUT,32*2**20,operation='Howea 与 Thrinax 的独立果体和名称审计')
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    verify=PALMS.parent.prev.verify
    origins=[
        verify(cli,predecessor.OUT,predecessor.RUN,['conclusion.json','protocol.json','questions.jsonl']),
        verify(cli,predecessor.prior.study.OUT,predecessor.prior.study.RUN,['sheets.json','index.json']),
        verify(cli,PALMS.parent.OUT,PALMS.parent.RUN,['case_results.jsonl','source-identity.json']),
        verify(cli,PALMS.OUT,PALMS.RUN,['index.json','case_results.jsonl']),
        verify(cli,PALMS.parent.prev.OUT,PALMS.parent.prev.RUN,['directory.json']),
    ]
    spec=dict(rule=RULE,pair=FOCAL,parents=origins,sources=SOURCES)
    if not (OUT/'registration.json').exists():
        history={}
        for key,term in [('method',METHOD),('method',predecessor.METHOD),('q','棕榈')]:
            answer=cli.request('/runs?'+urlencode({key:term,'limit':100}))
            history[term]=dict(total=answer['total'],ids=[r['id'] for r in answer['items']])
        assert history[METHOD]['total']==0
        save(OUT/'centre-search.json',history)
        plan=read(predecessor.OUT/'protocol.json')
        plan.update(title='两新属成熟红白果体、色阶与等长名称的独立实物审计',objective=RULE,criteria=RULE,
                    principle='Species-level ripe body and alias verification with separate shade-uncertain records.',
                    hypothesis='Equal-length names and red versus white ripe fruit may hold for a new nonoverlapping pair.',
                    alternatives='Broader colour range, third species using same name or mismatch of taxon, body or token length.',
                    analysis=dict(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(spec),selection=spec,
                                  required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility']))
        validate_plan(plan)
        check=cli.preflight(plan)
        assert any(x['run_id']==predecessor.RUN and 'same_acquisition_key' in x['reasons'] for x in check['matches'])
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','补核同科新属与明确成熟期，同时登记深红和棕红边界。',predecessor.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    shutil.copyfile(predecessor.OUT/'questions.jsonl',OUT/'questions.jsonl')
    with ThreadPoolExecutor(max_workers=3) as pool:
        evidence=list(pool.map(witness,SOURCES))
    old=PALMS.parent.old
    sheets=read(predecessor.prior.study.OUT/'sheets.json')
    shortlist={r['taxon']:r for r in PALMS.parent.lines(PALMS.parent.OUT/'case_results.jsonl')}
    previous=read(predecessor.OUT/'conclusion.json')
    checked_names={old.bot.norm(a):set() for n,a,h in FOCAL}
    def catalogue(taxon,aliases):
        for alias in aliases:
            key=old.bot.norm(alias)
            if key in checked_names:checked_names[key].add(taxon)
    for n,c in sheets.items():catalogue(n,c['aliases'])
    for c in read(PALMS.OUT/'index.json')['cards'].values():catalogue(c['taxon'] or c['display'],c['aliases'])
    for c in PALMS.parent.lines(PALMS.OUT/'case_results.jsonl'):catalogue(c['title'] or c['taxon'],c['aliases'])
    for n,c in read(PALMS.parent.prev.OUT/'directory.json')['cards'].items():catalogue(n,c['aliases'])
    lengths=old.native_lengths()
    gates={r['key']:r['verified'] for r in evidence}
    forms=[]
    used={'Crataegus','Pseudocydonia','Adonidia','Cyrtostachys','Ptychosperma','Chamaedorea'}
    for n,a,h in FOCAL:
        result=PALMS.get('https://api.gbif.org/v1/species/match',dict(name=n,kingdom='Plantae',strict='true')).json()
        identity={k:result.get(k) for k in ('usageKey','canonicalName','genus','family','matchType','rank','status')}
        gates[n+'_taxon']=identity['canonicalName']==n and identity['family']=='Arecaceae' and identity['genus']==n.split()[0] and (
            identity['rank'],identity['matchType'],identity['status'])==('SPECIES','EXACT','ACCEPTED')
        gates[n+'_name']=sheets[n]['verified'] and a in sheets[n]['aliases'] and checked_names[old.bot.norm(a)]=={n} and old.identity_ok(a,n)
        gates[n+'_membership']=n in previous['unreviewed'] and shortlist[n]['colour']==h and n.split()[0] not in used
        forms.append(dict(taxon=n,alias=a,primary=h,trait_description=shortlist[n].get('description'),identity=identity,
                          common=list(lengths(a,'common')),latin=list(lengths(n,'latin')),words=len(a.split())))
    gates['length']=all(forms[0][x]==forms[1][x] for x in ('common','latin','words'))
    previous_count=previous['verified_mature_pairs']
    save(OUT/'conclusion.json',dict(gates=gates,forms=forms,aliases={k:sorted(v) for k,v in checked_names.items()},
        broader_pair=all(gates.values()),strict_pair=False,strict_count=previous_count,target=12,gpu_seconds=0,
        strict_reason='IDtools has red or maroon at maturity. Keep the pair in a separately marked broad-hue pool, pending a frozen rule or a less variable red species.'))
    write_questions(OUT/'case_results.jsonl',evidence)
    (OUT/'runtime.log').write_text('Two proposed species, seven source checks, original native tokenizer; no model execution.\n',encoding='utf8')
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'runtime.log':'log','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','核对两新属与成熟果体，保留色阶歧义。')
    readback(center,OUT,RUN,rec)
    print(rec['receipt_sha256'],gates,flush=True)


if __name__=='__main__':
    main()
