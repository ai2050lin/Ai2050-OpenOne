"""Adjudicate one red/black pair from exact vernacular, synonym and fruit-body references."""
from io import BytesIO
from pathlib import Path
import hashlib
import re
import shutil
import sys
import requests
import palm_idtools_names as study
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)

OUT=study.OUT.parent/'palm_odon_name_witness_v1'
METHOD='palm-botanical-name-witness.v1'
RUN='palm-botanical-name-witness-v1'
RED='Adonidia merrillii'
BLACK='Cyrtostachys renda'
NAMES=["Merrill's Palm",'Lipstick Palm']
GUAM='https://www.uog.edu/_resources/files/extension/publications/1977_Life_on_Guam_Schoolyard_Surveys.pdf'
MYBIS='https://www.mybis.gov.my/art/160'
DOI='10.1007/s12225-009-9096-4'
RULE=('Target only Adonidia merrillii and Cyrtostachys renda. The old material had ripe hue on both but no '
      'verified pair of names with equal words and token lengths. Match the exact field Merrill\'s Palm from NParks '
      'to the Guam schoolyard survey under Veitchia merrillii, with species-specific authoritative synonym link. '
      'Require the independent 1977 survey PDF and page 16 (printed 12); check the names appear adjacently. '
      'Use the verified NParks and independent GRIN English Lipstick Palm. Check all three archived directories '
      'for conflicting identities. Fruit body evidence: NParks/PalmTraits and UF account of ripe red fruit; '
      'black fruit maturity needs the Heatubun species treatment reproduced by Kew with separately retrievable '
      'corroboration explicitly citing that paper in MyBIS. The two views of that paper count once. Require the '
      'original two actual prompt frames for Latin and English names, identical word counts and token lengths, '
      'accepted different genera from the same family, and no overlap with previously verified pair. '
      'Any unmet item remains pending. Note surname cognacy and indirect lipstick association for later behavior.')


def main():
    checked_dir(OUT,32*2**20,operation='成熟红黑果体单对实物审计')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    npk=study.nparks
    verify=npk.parent.prev.verify
    earlier=verify(cli,study.OUT,study.RUN,['conclusion.json','pairs.json','index.json','sheets.json','protocol.json','questions.jsonl'])
    proof=verify(cli,npk.OUT,'palm-nparks-ripe-pairs-v2',['case_results.jsonl','index.json','protocol.json'])
    history_dir=study.OUT.parent/'fruit_quince_source_supplement_layout_v1'
    historical=verify(cli,history_dir,'fruit-quince-ripe-source-layout-v1',['conclusion.json','protocol.json'])
    assert read(history_dir/'conclusion.json')['independently_supported_mature_pairs']==1
    spec=dict(rule=RULE,parents=[earlier,proof,historical],sources=[GUAM,MYBIS,study.SUPPLEMENTS[BLACK][0],DOI])
    if not (OUT/'registration.json').is_file():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        plan=read(study.OUT/'protocol.json')
        plan.update(title='关岛实物俗名与棕榈成熟红黑果体等长对的逐证据核验',objective=RULE,criteria=RULE,
                    principle='Same species link across time and names, two matched natural prompt frames, with publication and stage evidence.',
                    hypothesis='One missing independent vernacular attestation may complete a pair of unused genera.',
                    alternatives='A different species or anatomical part, ambiguous name, derived copy, or different tokenization.',
                    analysis=dict(method_version=METHOD,selection=spec,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(spec),
                                  required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(plan);c=cli.preflight(plan)
        assert any(x['run_id']==study.RUN and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','新俗名原件和异名连接补齐同科、等长的实物对。',study.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    rows=npk.parent.lines(npk.OUT/'case_results.jsonl')
    recs=[next(r for r in rows if r['taxon']==n) for n in (RED,BLACK)]
    gates={};evidence=[]
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    import pypdf
    def inspect(key,url,fn):
        record=dict(key=key,url=url)
        try:
            r=requests.get(url,timeout=(8,20))
            record['http']=r.status_code;r.raise_for_status()
            record.update(sha256=hashlib.sha256(r.content).hexdigest(),**fn(r))
        except (requests.RequestException,ValueError,IndexError) as exc:
            record.update(ok=False,error=type(exc).__name__)
        gates[key]=record['ok'];evidence.append(record)
    def page(r):
        pdf=pypdf.PdfReader(BytesIO(r.content))
        s=' '.join(pdf.pages[15].extract_text().replace('’',"'").split())
        match=re.search(r"Merrill's palm\s+Christmas palm.{0,45}?Veitchia merrillii",s,re.I)
        return dict(ok=bool(match),pdf_page=16,printed_page=12,source_text=match[0] if match else None)
    inspect('historical_name',GUAM,page)
    def synonym(r):
        title,values=npk.fields_of(r.text)
        synonyms=values.get('synonyms','')
        return dict(ok=title==RED and bool(re.search(r'\bVeitchia merrillii\b',synonyms)),title=title,listed_synonyms=synonyms)
    inspect('historical_identity',recs[0]['url'],synonym)
    def black_body(r):
        s=npk.clean(r.text)
        m=re.search(r'fruits are ellipsoid.{0,160}?black when ripe.{0,50}?Heatubun.{0,24}?2009',s,re.I)
        return dict(ok=BLACK.casefold() in s.casefold() and bool(m),source_publication=DOI,
                    anatomical_observation='mature fruit black, initially light green' if m else None)
    inspect('black_fruit_article',MYBIS,black_body)
    prior=read(study.OUT/'conclusion.json')
    gates['red_fruit_article']=prior['supplements'][RED]['ripe_body']
    gates['identity_and_hue']=all(r['gbif']['canonicalName']==n and r['gbif']['status']=='ACCEPTED'
                                   and r['gbif']['family']=='Arecaceae' and r['mature'].lower()==r['colour']==hue
                                   for n,hue,r in zip((RED,BLACK),('red','black'),recs))
    old=npk.parent.old
    norm=old.bot.norm
    options=read(study.OUT/'pairs.json')['options']
    gates['black_independent_name']=any(v['taxon']==BLACK and v['alias']==NAMES[1] and 'GRIN Taxonomy' in v['sources'] for v in options)
    conflicts={norm(n):set() for n in NAMES}
    def check(n,aliases):
        for a in aliases:
            if norm(a) in conflicts:conflicts[norm(a)].add(n)
    for r in rows:check(r.get('title') or r['taxon'],r.get('aliases',[]))
    for c in read(npk.OUT/'index.json')['cards'].values():check(c['taxon'] or c['display'],c['aliases'])
    for n,c in read(npk.parent.prev.OUT/'directory.json')['cards'].items():check(n,c['aliases'])
    for n,c in read(study.OUT/'sheets.json').items():check(n,c['aliases'])
    gates['both_names']=all(n in r['aliases'] and old.identity_ok(n,r['taxon']) and conflicts[norm(n)]=={r['taxon']} for n,r in zip(NAMES,recs))
    length=old.native_lengths()
    lengths=[dict(taxon=n,name=a,latin=list(length(n,'latin')),common=list(length(a,'common')),words=len(a.split())) for n,a in zip((RED,BLACK),NAMES)]
    gates['matched']=all(lengths[0][k]==lengths[1][k] for k in ('latin','common','words'))
    gates['disjoint_with_previous']=len({RED.split()[0],BLACK.split()[0],'Crataegus','Pseudocydonia'})==4
    passed=all(gates.values())
    write_questions(OUT/'case_results.jsonl',evidence)
    save(OUT/'conclusion.json',dict(gates=gates,lengths=lengths,new_pair=int(passed),verified_mature_pairs=1+int(passed),
         required=12,material_gate=False,possible_lexical_confound=['Merrill surname echoes species epithet','lipstick may cue red despite black fruit'],
         documentation=evidence,conflicts={n:sorted(v) for n,v in conflicts.items()},new_gpu_seconds=0))
    shutil.copyfile(study.OUT/'questions.jsonl',OUT/'questions.jsonl');shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('Cross-checked accepted species, two named sources, botanical organ and frozen tokenizer. Added pair: '+str(passed)+'\n',encoding='utf8')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'runtime.log':'log',Path(__file__).name:'script','preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','逐项保存正反证据、长度与材料门。')
    readback(center,OUT,RUN,rec);print('verified',rec['receipt_sha256'],gates,lengths,flush=True)


if __name__=='__main__':
    main()
