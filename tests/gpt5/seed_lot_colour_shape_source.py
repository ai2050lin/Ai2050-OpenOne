"""Join the published Lazio common-bean seed-lot nomenclature and morphology."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

from colour_community_fixed_groups import parent_receipt
from colour_designer_source_inventory import normalize, receipt_metadata
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
from white_cap_morphology_source import OUT as CAP
from white_source_shape_field_preflight import lines


OUT = CAP.parent / 'seed_lot_colour_shape_source_v1'
OLD_BEANS = CAP.parent / 'bean_seedcoat_material_v1'
SCRIPT = Path(__file__)
METHOD = 'white-gray-seed-lot-colour-shape-source.v1'
RUN = 'white-gray-seed-lot-colour-shape-source-v1'
PAPER = 'https://doi.org/10.3390/plants12040744'
URL = 'https://mdpi-res.com/d_attachment/plants/plants-12-00744/article_deploy/plants-12-00744-s001.zip'
PIN = 'bf0aea086f7e634629a04076382b04da0da67a6fa74a1a76644b39d7b83de445'
PINS = {'Table S1.xls':'3e9fd203717390d971c8ecd5d5586575da354a5e24a2e547d89e2b5fde4c58ca',
        'Table S3.xls':'b8f4aeb95c00254fb16d6728348fdedb2befb246484508b43875d4fe8a456ba0'}
WHEEL_SHA = 'ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9'
SHAPES = {1:'round',2:'oval',3:'cuboid',4:'kidney',5:'truncate'}
COLOURS = {1:'black',2:'brown',3:'maroon',4:'gray_brown_green_composite',5:'yellow_green_composite',
           6:'cream_buff_composite',7:'pure_white',11:'green_olive_composite',12:'red'}
CUES = set('bianco bianca bianchi bianche nero nera neri nere rosso rossa rossi rosse grigio grigia grigi grigie '
           'verde verdi giallo gialla gialli gialle cenerino cenerina marrone white gray grey red black green'.split())
RULES = {
    'source':'Primary article and pinned Table S1 and Table S3. Each accession is one seed lot. Authors measured phenotypes on a random sample of 20 seeds per accession. Read all 114 numbered rows including alternate ID formats; match accession ID and published row number, audit both names separately. Keep only research phenotype columns. No site coordinates, donor information, genetic markers or whole spreadsheet export retained.',
    'bound':'Use the paper’s categories. Colour codes 4 and 6 are composites and never establish pure gray. A plain colour must have SCP 0 and exactly one nonzero colour code shared by the fields (same nonzero code twice is allowed). White requires code 7. Unknowns, mixed patterns and other codes are retained as unavailable for strict white/gray.',
    'family':'Conservatively group by normalized S1 common name and flag exact string overlaps with the historical bean roster. A descriptive name is consistent when all its observed lots have identical (plain colour, shape), no missing trait and consistent names in S1/S3. Keep observed aliases and homonyms as unresolved if not independently certified here. All accessions are one species (Phaseolus vulgaris), and do not increase independent cross-species family count.',
    'control':'Count matching-shape pure-white vs gray option capacity; also report descriptive, non-overlapping maximum pair counts against red or brown, after excluding exact name overlaps and colour-name tokens. Those figures are upper bounds at common-name grain; there is no Qwen behavior or prompt eligibility in this audit.',
}


def log(msg):
    print(msg,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(msg,file=stream,flush=True)


def published_tables(wheel):
    if file_sha(wheel)!=WHEEL_SHA:
        raise ValueError('Pinned read-only xlrd wheel does not match')
    sys.path.insert(0,str(wheel.resolve()))
    import xlrd
    if xlrd.__version__!='2.0.2':
        raise ValueError('Unexpected XLS reader version')
    with urlopen(Request(URL,headers={'User-Agent':'AI2050 research source inventory'}),timeout=25) as response:
        package = response.read(5*2**20+1)
    if sha256(package).hexdigest()!=PIN:
        raise ValueError('Published supplement does not match its frozen bytes')
    sections = {}
    with ZipFile(BytesIO(package)) as source:
        for filename,sha in PINS.items():
            item, = (entry for entry in source.infolist() if entry.filename.endswith('/'+filename))
            if item.file_size>128*1024:
                raise ValueError('Published table exceeds its declared read budget')
            raw = source.read(item)
            if sha256(raw).hexdigest()!=sha:
                raise ValueError(f'Pinned member changed: {filename}')
            table = xlrd.open_workbook(file_contents=raw).sheet_by_index(0)
            id_heading = 'ARSIAL_code' if filename=='Table S1.xls' else 'ARISAL_code'
            columns = [id_heading,'Common name','Accession name']
            if filename=='Table S3.xls':
                columns.extend(['SCP','CSCD','CSCL','prevalent','SSH','morpho code'])
            head = table.row_values(1)
            rows = {}
            for i in range(2,table.nrows):
                order = integer(table.cell_value(i,0))
                if order is None or not 1<=order<=114:
                    continue
                accession = table.cell_value(i,head.index(id_heading))
                if not isinstance(accession,str) or not accession.strip() or accession in rows:
                    raise ValueError(f'Missing or duplicate accession ID: row {i+1}')
                rows[accession] = {c:table.cell_value(i,head.index(c)) for c in columns[1:]} | {'row':i+1,'order':order}
            if len(rows)!=114 or {r['order'] for r in rows.values()}!=set(range(1,115)):
                raise ValueError(f'Expected all 114 published IDs: {filename}')
            sections[filename] = rows
    return sections['Table S1.xls'],sections['Table S3.xls']


def prepare(client,center,wheel):
    queries = {}
    for field, term in [('method',METHOD),('q','ARSIAL'),('q','拉齐奥'),('q','种皮'),('q','同批种子')]:
        page = client.request('/runs?'+urlencode({field:term,'limit':60}))
        queries[term] = {'total':page['total'],'ids':[r['id'] for r in page['items']]}
    if queries[METHOD]['total']:
        raise ValueError('Identical source audit already registered')
    recent = receipt_metadata(center,CAP,('protocol.json','conclusion.json'))
    earlier = parent_receipt(client,OLD_BEANS,('case_results.jsonl','conclusion.json'))
    if earlier['status'] not in ('current_center_verified','historical_local_verified_current_center_404'):
        raise ValueError('Historical bean name panel does not verify')
    seen = {normalize(n) for row in lines(OLD_BEANS/'case_results.jsonl')
            for n in [row['noun'],*row['aliases'],*row['designations']] if isinstance(n,str)}
    log('Deduplication complete. Reading only the pinned two sheets and the accession/phenotype columns.')
    names,traits = published_tables(wheel)
    if names.keys()!=traits.keys():
        raise ValueError('Tables did not join one-to-one')
    rows = []
    for accession,a in names.items():
        b = traits[accession]
        name,full = [str(a[k]).strip() for k in ('Common name','Accession name')]
        trait_name,trait_full = [str(b[k]).strip() for k in ('Common name','Accession name')]
        if a['order']!=b['order']:
            raise ValueError(f'Published numbering changed between S1 and S3: {accession}')
        rows.append(dict(case_id=accession, common_name=name,accession_name=full,source_rows=[a['row'],b['row']],
                         phenotype_table_common_name=trait_name,phenotype_table_accession_name=trait_full,
                         exact_table_names_align=(name.casefold(),full.casefold())==(trait_name.casefold(),trait_full.casefold()),
                         species='Phaseolus vulgaris',sample_scope='seed lot, author protocol samples 20 seeds per accession',
                         codes={k:b[k] for k in ('SCP','CSCD','CSCL','prevalent','SSH','morpho code')},
                         exact_historical_name_overlap=normalize(name) in seen or normalize(full) in seen,
                         colour_word_cues=sorted(set(normalize(name).split())&CUES)))
    write_questions(OUT/'questions.jsonl',rows)
    plan = read(CAP/'protocol.json')
    source = dict(article=PAPER,supplement_url=URL,supplement_sha256=PIN,table_sha256=PINS,
                  reader='xlrd 2.0.2',reader_wheel_sha256=WHEEL_SHA,scope='Selected phenotypic facts only, no raw XLS redistributed.')
    selected = dict(source=source,rules=RULES,earlier=earlier,cap_audit=recent,shape_codes=SHAPES,colour_codes=COLOURS)
    # JSON hashes require string dictionary keys before passing through the HTTP serializer.
    selected['shape_codes'] = {str(k):v for k,v in SHAPES.items()}
    selected['colour_codes'] = {str(k):v for k,v in COLOURS.items()}
    code = file_sha(SCRIPT)
    roster = file_sha(OUT/'questions.jsonl')
    plan.update(title='同批种子的种皮色与形状：拉齐奥实物联合标签容量',
                objective='核查白灰材料是否能从同一实物批次同时获得部位颜色、形状和身份。',
                principle='按 accession ID 将原始 S1/S3 一对一联结，保留原形态码，保守核对纯色和同形容量。',
                hypothesis='实测联合标签能补足形状真值；白灰独立家族是否够用由同范围计数决定。',
                alternatives='色码合并灰棕绿、混纹、同名不同材料、品系相关与低知名度。',
                criteria=RULES['bound']+' '+RULES['family'],entrypoint_sha256=code,execution_args=[])
    plan['dataset'] |= dict(id='lazio-common-bean-seed-lot-source-pinned',revision=PIN[:12],case_count=len(rows),
                           content_sha256=roster,questions_file_sha256=roster,split_manifest_sha256=digest(rows),
                           exposure='Open phenotype literature, exact-name comparison to open historical North American bean study.')
    plan['acquisition'] = dict(model_id='Published Lazio primary seed-lot tables, CPU only',model_snapshot=digest(source),
        tokenizer_sha256=digest('none'),code_sha256=code,entrypoint_sha256=code,questions_file_sha256=roster,inputs_sha256=PIN,
        environment_sha256=digest(['Python','xlrd 2.0.2',WHEEL_SHA]),seed=0,precision='native categorical descriptors',
        generation={'model_forward':False},capture=dict(layers=['primary source'],readouts=['SCP','CSCD','CSCL','SSH'],boundary=RULES['source']))
    plan['analysis'] = dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(selected),selection=selected,
                            required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    preflight = client.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Equivalent source audit already exists')
    reg = client.start(preflight,RUN,'new_acquisition','新独立资料首次核对同一批实物的种皮和形态。','')
    if reg['preflight_id']!=preflight['preflight_id'] or reg['plan_sha']!=digest(plan):
        raise ValueError('Source registration changed')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',preflight)
    save(OUT/'centre-search.json',dict(queries=queries,earlier=earlier,cap_audit=recent))
    save(OUT/'registration.json',reg)


def integer(value):
    if isinstance(value,(int,float)) and value==int(value):
        return int(value)
    if isinstance(value,str) and re.fullmatch(r'\d+',value.strip()):
        return int(value.strip())
    return None


def analyse():
    rows = lines(OUT/'questions.jsonl')
    grouped = defaultdict(list)
    for row in rows:
        codes = row['codes']
        pattern, a, b, shape = [integer(codes[k]) for k in ('SCP','CSCD','CSCL','SSH')]
        hues = {a,b}-{0,None}
        plain = next(iter(hues)) if pattern==0 and len(hues)==1 and a is not None and b is not None else None
        row.update(shape=SHAPES.get(shape),source_colour_codes=sorted(hues),plain_colour=COLOURS.get(plain),
                   pure_white=plain==7,pure_gray=False,model_competition_measured=False)
        grouped[normalize(row['common_name'])].append(row)
    clean, conflicts = [], []
    for name,lots in sorted(grouped.items()):
        traits = {(r['shape'],r['plain_colour']) for r in lots}
        if len(traits)>1:
            conflicts.append(dict(name=name,lots=[r['case_id'] for r in lots],
                                  traits=[list(t) for t in sorted(traits,key=str)]))
        if len(traits)!=1 or any(r['exact_historical_name_overlap'] or r['colour_word_cues'] or not r['exact_table_names_align'] for r in lots):
            continue
        shape, colour = next(iter(traits))
        if shape and colour:
            clean.append(dict(name=name,shape=shape,colour=colour,lots=[r['case_id'] for r in lots]))
    by_shape = {s:Counter(r['colour'] for r in clean if r['shape']==s) for s in SHAPES.values()}
    bounds = {other:sum(min(count['pure_white'],count[other]) for count in by_shape.values()) for other in ('pure_gray','brown','red')}
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'family_review.json',dict(consistent_plain_named_lots=clean,conflicts=conflicts,descriptive_pair_bounds=bounds))
    save(OUT/'conclusion.json',dict(joined_lots=len(rows),common_names=len(grouped),species=1,
        jointly_recorded_shapes=sum(r['shape'] is not None and bool(r['source_colour_codes']) for r in rows),
        known_shape=sum(r['shape'] is not None for r in rows),
        plain_lot_colours=dict(Counter(r['plain_colour'] for r in rows if r['plain_colour'] is not None)),
        grey_composite_lots=sum(4 in r['source_colour_codes'] for r in rows),cued_lots=sum(bool(r['colour_word_cues']) for r in rows),
        exact_historical_name_overlap=sum(r['exact_historical_name_overlap'] for r in rows),table_name_disagreement_lots=sum(not r['exact_table_names_align'] for r in rows),
        conflicting_common_names=len(conflicts),neutral_consistent_plain_names=len(clean),pools_by_shape=by_shape,
        descriptive_pair_bounds=bounds,verified_new_independent_white_gray_families=0,gpu_seconds=0))
    log(f'Same-lot checks complete {len(rows)}/{len(rows)}; {len(conflicts)} conflicting common names.')


def main():
    checked_dir(OUT,48*2**20,operation='拉齐奥种皮色和形态资料联结')
    client,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client,center,Path(sys.argv[1]))
    if not (OUT/'conclusion.json').exists():
        analyse()
    files = {'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
             'conclusion.json':'results','runtime.log':'log','family_review.json':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    files[SCRIPT.name]='script'
    manifest = OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt = read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','同一实物种子批次的种皮颜色和粒形联合标签。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
