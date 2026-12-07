"""Document one extra genus-disjoint matched fruit pair and conflicting visible-hue controls."""
from io import BytesIO
from pathlib import Path
import hashlib
import re
import shutil
import sys
import requests
import palm_botanical_name_witness as prior
import palm_nparks_mature_pairs as palms
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)

OLD=prior.OUT.parent/'palm_unmatched_sources_v1'
OUT=prior.OUT.parent/'palm_unmatched_sources_v2'
METHOD='palm-unmatched-source-cells.v2'
RUN='palm-unmatched-source-cells-v2'
SPECIES=[('Ptychosperma elegans','solitaire palm','red'),('Chamaedorea elegans','parlor palm','black')]
FLORIDA='https://ask.ifas.ufl.edu/publication/'
SOURCES=[
    ('red_body','https://cqclandcarenetwork.org.au/plants/solitary-palm/',SPECIES[0][0],r'bright red when ripe',None),
    ('red_alias',FLORIDA+'FR313',SPECIES[0][0],r'fruits are bright red',None),
    ('black_body','https://gardeningsolutions.ifas.ufl.edu/pdf/mgv/outreach/guide_flowers_foliage.pdf',SPECIES[1][0],
     r'from green to orange as the small black fruits mature',70),
    ('black_alias',FLORIDA+'fp119',SPECIES[1][0],r'rounded black drupes',None),
    ('contrary_windmill','https://journals.flvc.org/edis/article/download/143146/148786','Trachycarpus fortunei',r'fruit color:\s*blue',1),
    ('contrary_foxtail',FLORIDA+'fr304','Wodyetia bifurcata',r'orange to red when ripe',None),
]
RULE=('Follow up on public PalmTraits taxa represented in the already archived 82-species FDACS/USDA '
      'IDtools index outside the four previously verified genera. Report the exact index intersection. '
      'Verify the specific Solitaire/Parlor pair using the previously recorded spellings, true native '
      'token lengths across two frames, original word/cue filters, absence of current conflicting '
      'taxa in the three archived catalogues, and exact accepted GBIF species and family. Require '
      'each alias in the IDtools fact and an independent university profile, PalmTraits single main '
      'hue, organ-specific mature evidence from Central Queensland Coast Landcare for red and UF '
      'extension guide page 71 for black, plus fruit colour in the UF species profile. Mark known '
      'alternative tree records as contradictions when UF reports blue instead of black or orange '
      'to red instead of singleton red. Never count the two UF publications as separate independent '
      'institutions. Sources targeted after public discovery; material study only, no blind model test.')


def main():
    checked_dir(OUT,32*2**20,operation='剔除已用属，核对独立棕榈物名和成熟果色')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    verify=palms.parent.prev.verify
    orig=verify(cli,prior.OUT,prior.RUN,['case_results.jsonl','protocol.json','conclusion.json'])
    source=verify(cli,palms.parent.OUT,palms.parent.RUN,['case_results.jsonl','source-identity.json'])
    itp=verify(cli,prior.study.OUT,prior.study.RUN,['sheets.json','pairs.json','index.json'])
    memberships=verify(cli,palms.OUT,'palm-nparks-ripe-pairs-v2',['case_results.jsonl','index.json'])
    directory=verify(cli,palms.parent.prev.OUT,palms.parent.prev.RUN,['directory.json'])
    failed=verify(cli,OLD,'palm-unmatched-source-cells-v1',['conclusion.json','case_results.jsonl','protocol.json'])
    spec=dict(rule=RULE,parents=[orig,source,itp,memberships,directory,failed],sources=SOURCES,
              recovery='Earlier PDF URL now returns HTML. Obtain the same windmill palm species account via the UF EDIS journal archive. Check PDF signature and report PDF read errors independently for each item.')
    if not (OUT/'registration.json').is_file():
        from urllib.parse import urlencode
        history={}
        for key,term in [('method',METHOD),('q','棕榈'),('q','第三对')]:
            result=cli.request('/runs?'+urlencode({key:term,'limit':100}))
            history[term]=dict(total=result['total'],ids=[r['id'] for r in result['items']])
        assert history[METHOD]['total']==0
        save(OUT/'centre-search.json',history)
        p=read(prior.OUT/'protocol.json')
        p.update(title='再添未用属的成熟果色同科等长对与可见果色争议',objective=RULE,criteria=RULE,
                 hypothesis='Species omitted from the NParks intersection may supply additional matched genera with exact ripe-body colours.',
                 alternatives='Conflicting ripeness descriptions, hue blends, colour of an inflorescence stalk, alias collision or length mismatch.',
                 principle='Intersect credited material sources; check the same scientific identity, anatomical stage, four prompt cells and previous usage.',
                 analysis=dict(method_version=METHOD,selection=spec,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(spec),required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility']))
        validate_plan(p);c=cli.preflight(p)
        assert any(x['run_id']=='palm-unmatched-source-cells-v1' and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','用同一论文的 EDIS 存档恢复旧 PDF，沿用物种、原判据与属计数。','palm-unmatched-source-cells-v1'))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    import pypdf
    names=read(prior.study.OUT/'sheets.json')
    previous_table={r['taxon']:r for r in palms.parent.lines(palms.parent.OUT/'case_results.jsonl')}
    used={'Crataegus','Pseudocydonia','Adonidia','Cyrtostachys'}
    scope=sorted(k for k in names if k in previous_table and k.split()[0] not in used)
    forms={k:a for k,a,hue in SPECIES}
    gates={};evidence=[]
    def check(item):
        key,url,taxon,pattern,page=item
        e=dict(key=key,url=url,taxon=taxon,page=page+1 if page is not None else None)
        try:
            r=palms.get(url);r.raise_for_status()
            e.update(http=r.status_code,final_url=r.url,content_type=r.headers.get('Content-Type'))
            if page is not None:
                if not r.content.startswith(b'%PDF'):
                    raise ValueError('PDF signature missing')
                t=pypdf.PdfReader(BytesIO(r.content)).pages[page].extract_text().replace('‐','-')
            else:
                t=palms.clean(r.text)
            txt=' '.join(t.split())
            m=re.search(pattern,txt,re.I)
            e.update(sha256=hashlib.sha256(r.content).hexdigest(),named=taxon.casefold() in txt.casefold(),
                     evidence=m[0] if m else None,alias_in_profile=forms.get(taxon,'not applicable').casefold() in txt.casefold())
            e['verified']=bool(e['named'] and m)
        except (requests.RequestException,ValueError,IndexError,pypdf.errors.PdfReadError) as exc:e.update(verified=False,error=type(exc).__name__)
        return e
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as pool:evidence=list(pool.map(check,SOURCES))
    for e in evidence[:4]:
        gates[e['key']]=bool(e['verified'] and (not e['key'].endswith('_alias') or e['alias_in_profile']))
    old=palms.parent.old;norm=old.bot.norm
    ambiguity={norm(a):set() for n,a,h in SPECIES}
    def add(n,aliases):
        for a in aliases:
            k=norm(a)
            if k in ambiguity:ambiguity[k].add(n)
    for n,c in names.items():add(n,c['aliases'])
    for c in read(palms.OUT/'index.json')['cards'].values():add(c['taxon'] or c['display'],c['aliases'])
    for r in palms.parent.lines(palms.OUT/'case_results.jsonl'):add(r['title'] or r['taxon'],r.get('aliases',[]))
    for n,c in read(palms.parent.prev.OUT/'directory.json')['cards'].items():add(n,c['aliases'])
    lengths=old.native_lengths();panels=[];ids=[]
    for n,a,hue in SPECIES:
        g=n.split()[0]
        m=palms.get('https://api.gbif.org/v1/species/match',dict(name=n,kingdom='Plantae',strict='true')).json()
        gproof={k:m.get(k) for k in ('canonicalName','family','genus','usageKey','status','rank','matchType')}
        ids.append(gproof)
        gates[g+'_identity']=bool(gproof['canonicalName']==n and gproof['family']=='Arecaceae' and gproof['genus']==g
                                  and gproof['status']=='ACCEPTED' and gproof['rank']=='SPECIES' and gproof['matchType']=='EXACT')
        gates[g+'_name']=bool(n in scope and names[n]['verified'] and a in names[n]['aliases'] and
                              old.identity_ok(a,n) and ambiguity[norm(a)]=={n} and previous_table[n]['colour']==hue)
        panels.append(dict(taxon=n,alias=a,colour=hue,latin=list(lengths(n,'latin')),common=list(lengths(a,'common')),words=len(a.split())))
    gates['matched_length']=all(panels[0][k]==panels[1][k] for k in ('words','latin','common'))
    gates['disjoint']=len(used|{n.split()[0] for n,a,h in SPECIES})==len(used)+2
    before=read(prior.OUT/'conclusion.json')['verified_mature_pairs']
    passed=all(gates.values())
    save(OUT/'conclusion.json',dict(previous=before,new=int(passed),verified_mature_pairs=before+int(passed),required=12,
        material_gate=before+int(passed)>=12,index_overlap=len(scope),unreviewed=sorted(set(scope)-{n for n,a,h in SPECIES}-{e['taxon'] for e in evidence[4:]}),
        gates=gates,identities=ids,panels=panels,ambiguity={k:sorted(v) for k,v in ambiguity.items()},
        contrary={e['taxon']:dict(dataset=previous_table[e['taxon']]['colour'],other=e.get('evidence'),verified=e['verified']) for e in evidence[4:]},new_gpu_seconds=0))
    write_questions(OUT/'case_results.jsonl',evidence)
    shutil.copyfile(prior.OUT/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('Compared explicit maturity, common names and equal native token lengths. Positive material gate for this pair: '+str(passed)+'\n',encoding='utf8')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           'runtime.log':'log',Path(__file__).name:'script','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','保留实物对、各项门槛与冲突颜色出处。')
    readback(center,OUT,RUN,rec);print(rec['receipt_sha256'],gates,flush=True)


if __name__=='__main__':
    main()
