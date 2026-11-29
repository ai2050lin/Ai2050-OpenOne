"""Audit the provenance and sampling unit of published eggshell colours."""
from pathlib import Path
from urllib.parse import urlencode
import sys
import csv
import json
import os
import re
import shutil
import subprocess
import zipfile

from colour_request_join import BASE, ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan, write_lines

OUT = BASE / 'eggshell_source_audit_v1'
TITLE = '同科鸟种的蛋壳底色能否从独立实物资料中区分'
METHOD = 'eggshell-ground-colour-independent-reference.v1'
WHY = '分开测量书籍分类的底色与斑点、蛋壳反射谱的标本取样、谱与人类色名的对应及独立家族数；首次检查是否有足够材料比较鸟种身份与属科默认。'
TERMS = ['蛋壳', '卵壳', '底色', '鸟卵', 'eggshell', 'maculation', 'eggshell pigments', '8kprr4xmq', '2q3r2', '0012054', '羽区', 'CUB', '鸟皮', '鸟喙']

def history(token):
    checked_dir(OUT, 256*2**20, operation='蛋壳资料查重与原始表检查')
    archive = Client(token_file=token)
    queries = []
    for field, term in [('method', METHOD), *(('q', term) for term in TERMS)]:
        found = archive.request('/runs?' + urlencode({field:term, 'limit':60}))
        queries.append(dict(term=term,total=found['total'],hits=[(r['id'], r['plan']['title']) for r in found['items']]))
    parents = {}
    for name in ['typical_photo_conflict_v1','fresh_bird_identity_v1','bird_part_material_v1','bird_spectra_v1','bird_photo_spectrum_join_v1']:
        folder = BASE/name
        src = next((p for p in (folder/'closeout.json',folder/'server-receipt.json') if p.is_file()),None)
        if not src:
            parents[name] = dict(missing='Local receipt unavailable here')
            continue
        local = read(src)
        rid = local.get('run') or local['run_id']
        receipt = archive.request('/runs/'+rid+'/receipt?verify=true')
        assert receipt['readback_verified'] and receipt['receipt_sha256']==(local.get('receipt') or local['receipt_sha256'])
        parents[name] = dict(run=rid,receipt=receipt['receipt_sha256'],review=receipt['evidence_status'])
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY,scope='Run metadata and authorized receipt identities only. No sealed bird inputs or outcomes opened. Partial archive search does not certify a bird was never exposed.'))
    print('Formal duplicate search:',[(q['term'],q['total']) for q in queries],flush=True)

if __name__=='__main__' and sys.argv[1]=='history':
    history(sys.argv[2])

RULE=dict(identity='English and family from exact accepted eBird species binomial only (case/underscore/space normalized); changes, unverified synonyms and inspecific names marked missing, no positional joins. Hanley IDs require an explicit published key. Public past CUB species-name inventory is a conservative indicator of potential old identity exposure, not a licence to open holds. Bird-related prior results are not egg measurements. Common and Latin names both checked for colour cues. One disjoint pair per family, prefer two congeneric birds; also report liberal same-family capacity before exclusions.',
    reference='Strict primary per species: linked book colour explicitly applicable to ground colour or separately documented absence of spots, checked human wording, independent named per-egg or clutch measurements sufficient to check repeatability and appreciable ground-colour contrast, verified taxonomy, two true names free of explicit colour hints. Reject unknown source overlap for strict confirmation. Spectra per species are observations, not separate clutches. Qwen requires original gate of >=24 independent qualified families; under gate no Qwen, no mechanistic inference. Do not reconstruct anonymous identities by alphabetical ordering, nearest hue or phylogenetic relatives.',
    spectral='Retain every native wavelength and reflectance without extrapolation. Descriptive partial-range D50/1931 2-degree Lab from 400..700 nm; 1 nm grid interpolation, percent/100, normalize XYZ by a perfectly reflecting reference restricted to same wavelengths. No mapping from pigment, RGB or bird cone peaks directly to English labels. If >=24 independently qualified family pairs, predict book classes from the focal spectrum via nearest class centroid fitted on other families, compare identical mapping from a within-genus (then family) other-species spectrum. Human colour classification withheld below threshold. No physical pigment inference.',
    secondary='Prespecified auxiliary target: does the Cassey Figure S1 bird-visual medium/long peak help predict the BOOK indicator blue vs brown/white? Only exact binomial + accepted family + decoded vector-legend records. Deterministic family split using SHA256("egg-v1|"+family) first byte <128 = training, others held. Fit P(book blue|peak) by Laplace smoothing from discovery species; compare held Brier to training global prevalence (same smoothing) and to the identical lookup averaged over the OTHER observed members of its own genus (fallback family; no held family label read for prediction). Report separate matched denominators and genus-only; equal family mean, paired 95% whole-family bootstrap seed 3228, 5000 draws. Require >=24 held independent matched families, both controls beaten and both lower bounds >0 for a transfer claim. Retain counterexamples. Figure colours are diagram keys, expressly not human colour names. If incomplete, report from readable subset; disclose attrition. No claims of museum-source independence from Hanley.',
    errors='Author-averaged spectra, dated museum storage, measurement angles, sparseness of taxonomic names, possible shared Tring collections, category conflict and unreadable books or archive components each kept visible. Distinguish an unavailable comparison from zero benefit. Report all counts with correct unit.')

def figure(colour):
    runtime=os.environ.get('AI2050_EGG_PDF_PYTHON') or str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
    return json.loads(subprocess.check_output([runtime,'-B','-X','utf8',str(Path(__file__).with_name('eggshell_figure.py')),str(OUT/'plos-phylogeny.pdf'),'colour' if colour else 'identities'],encoding='utf8'))

def normalized(name):
    return ' '.join(name.replace('_',' ').split())

def rows(name,sep=','):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))

def split(family):
    from hashlib import sha256
    return ('discovery' if sha256(('egg-v1|'+family).encode()).digest()[0]<128 else 'held') if family else 'unresolved'

def key():
    with zipfile.ZipFile(OUT/'spectra.zip') as z:t=z.read('README.txt').decode('cp1252')
    return {sid:normalized(n) for n,sid in re.findall(r'([A-Z][a-z]+[ _][a-z]+) is (sp[0-9]+)',t)}

def freeze(token):
    from chip_d50_transfer import D as CIE_DIR,CIE
    from hashlib import md5
    history=read(OUT/'history.json')
    inputs=read(OUT/'source-files.json')
    for n in ['book.csv','spectra.zip','taxonomy.csv','plos-phylogeny.pdf']:
        assert inputs[n]['sha256']==file_sha(OUT/n)
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ['eggshell_figure.py','eggshell_sources.py','eggshell_score.py']}
    for n,checksum in CIE.items():
        assert md5((CIE_DIR/n).read_bytes()).hexdigest()==checksum
        shutil.copyfile(CIE_DIR/n,OUT/n)
    published = [normalized(r['Species']) for r in rows('book.csv',';')]
    names=set(published)|set(figure(False))|set(key().values())
    tax={r['SCIENTIFIC_NAME']:r for r in rows('taxonomy.csv') if r['CATEGORY']=='species' and r['SCIENTIFIC_NAME'] in names}
    oldfile=BASE/'fresh_bird_identity_v1/species.jsonl'
    oldhash=read(BASE/'fresh_bird_identity_v1/readback.json')['species.jsonl']
    assert oldhash==file_sha(oldfile)
    old={normalized(json.loads(line)['taxon']) for line in oldfile.read_text('utf8').splitlines() if json.loads(line).get('taxon')}
    ids=key();mapped={n:s for s,n in ids.items()}
    qs=[]
    for n in sorted(names):
        t=tax.get(n,{})
        fam=t.get('FAMILY_SCI_NAME','')
        qs.append(dict(case_id=n,name=n,english=t.get('COMMON_NAME'),family=fam or None,fold=split(fam),source_id=mapped.get(n),prior_cub_identity=n in old))
    for i in range(1,637):
        sid='sp'+str(i)
        if sid not in ids:qs.append(dict(case_id=sid,name=sid,english=None,family=None,fold='unresolved',source_id=sid,prior_cub_identity=None))
    assert len(qs)==len({r['case_id'] for r in qs})
    write_lines(OUT/'questions.jsonl',qs)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(Path(__file__));sel=dict(rules=RULE,source=file_sha(OUT/'source-files.json'),deps=deps,prior_names=oldhash,cie={n:file_sha(OUT/n) for n in CIE})
    source=read(BASE/'typical_photo_conflict_v1/protocol.json')
    acq=dict(model_id='Published eggshell observations (external CPU audit)',model_snapshot=digest(inputs),tokenizer_sha256=digest('binomial names, figure and instrument schema'),questions_file_sha256=sha,inputs_sha256=digest([sha,sel]),entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest([sys.version,'pyreadr 0.5.4']),seed=3228,precision='published spectral doubles and categorical labels',generation=dict(model_forward=False),capture=dict(layers=['external observations'],readouts=['spectrum','book category','avian visual band'],boundary='museum species average, named plate scores; no model fields'))
    plan=source|dict(title=TITLE,objective=WHY,principle=RULE['reference'],criteria=RULE['secondary'],hypothesis='已核实物种的底色信息比属科先验更能预测另一来源的记录。',alternatives=RULE['errors'],family_ids=['real-object-color','eggshell-ground-colour'],entrypoint_sha256=code,execution_args=['analyse'],dataset=source['dataset']|dict(id=METHOD,revision=digest(inputs),case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(qs),exposure='Public external identities; no sealed model input or outcome. Family split fixed before scoring.'),acquisition=acq,analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'eggshell-reference-'+digest(plan)[:18],'new_acquisition',WHY,history['parents']['typical_photo_conflict_v1']['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py')
    print('Registered',reg['id'],len(qs),flush=True)

if __name__=='__main__' and sys.argv[1]=='freeze':freeze(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from eggshell_score import analyse
    analyse()
