"""Screen the official MEL voucher archive for same-cap colour and shape observations."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
import re
import shutil
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from colour_designer_source_inventory import receipt_metadata
from green_source_shape_technical import (
    CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
    file_sha,read,readback,save,validate_plan,write_questions,
)
from white_cap_morphology_source import OUT as PREVIOUS


OUT = PREVIOUS.parent/'avh_voucher_cap_material_v1'
SCRIPT = Path(__file__)
METHOD = 'white-gray-avh-voucher-source.v1'
RUN = 'white-gray-avh-voucher-source-v1'
BUILD = 'https://ipt.rbg.vic.gov.au/ipt/resource?r=mel_avh&v=1.227'
ARCHIVE = 'https://ipt.rbg.vic.gov.au/ipt/archive.do?r=mel_avh&v=1.227'
KEY = '4ce8e3f9-2546-4af1-b28d-e2eadf05dfd4'
DOI = 'https://doi.org/10.15468/rhzrxw'
RAW = 'mel-avh-archive.zip'
CAP = re.compile(r'\b(?:pileus|pilei|cap|caps)\b',re.I)
BOUNDARY = re.compile(r'[;\n.!?]|\b(?:gills?|lamellae|stipe|stem|spores?|veil|growing|substrate|stalk)\b',re.I)
NEUTRALS = re.compile(r'\b(white|gray|grey)\b',re.I)
OTHER_COLOUR = re.compile(r'\b(?:black|red|green|yellow|orange|pink|purple|brown|blue|cream|tan|buff|ivory)\b',re.I)
SUBREGION = re.compile(r'\b(?:margin|edge|rim|centre|center|scales?|spots?|patch(?:es)?|under(?:side)?|flecks?|flesh|attachment)\b',re.I)
VARIANT = re.compile(r'\b(?:fading|fades?|drying|dried|discolou?r(?:ed|ation)?|turn(?:s|ing)?|becom(?:e|es|ing)|initially|then|colourless|colorless)\b',re.I)
STAGE = re.compile(r'\b(mature|old|young|immature|juvenile)\b',re.I)
SHAPES = {
    'flat':r'flat|plane|applanate|flattened','convex':r'convex|hemispherical','conical':r'conical|cone.shaped',
    'bell':r'campanulate|bell.shaped','funnel':r'funnel.shaped|infundibuliform','shell':r'shell.shaped|fan.shaped',
    'depressed':r'depressed|sunken','umbonate':r'umbonate|umbo','spherical':r'globose|spherical',
}
ORDERS = {'Agaricales','Boletales','Russulales','Cantharellales','Polyporales','Hymenochaetales','Dacrymycetales'}
RULES = {
    'identity':'Official National Herbarium of Victoria (MEL) collection, CC BY 4.0, pinned IPL URL and exact bytes. Assess preserved Fungi vouchers in the fixed seven cap-bearing orders. Save catalog/occurrence identity and scientific name. No personal or geographic details, original archive or images transferred.',
    'candidate':'A single capped clause after cap or pileus and before punctuation or another anatomical part must have one exact white/gray word and one recognized form. Reject other hues, subsection words and changing conditions for the strict candidate tier. Track explicit young/mature stage within that same clause, and ambiguities across clauses. Inspect voucher notes manually later before certifying any physical paired fact.',
    'pair':'If both opposing neutral types occur at the same named species, shape and explicit stage on two separate catalog IDs, count once at that species/shape/stage grain. Neither individual voucher nor genetically identical name counts as a new independent study family automatically.',
    'limits':'Notes and normalization provide candidate observations, not human name-only typical colour votes, within-specimen measurement linkage for multi-specimen vials, synonym-cleared novelty or model competition. Keep zero fully certified new colour families until those requirements are separately checked.',
}


def log(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream,flush=True)


def fetch():
    dest = OUT/RAW
    if dest.exists():
        return file_sha(dest),dest.stat().st_size
    partial = OUT/(RAW+'.part')
    start = monotonic()
    count = 0
    h = sha256()
    request = Request(ARCHIVE,headers={'User-Agent':'AI2050 research source inventory'})
    with urlopen(request,timeout=32) as source, partial.open('wb') as stream:
        if source.headers.get_content_type()!='application/zip':
            raise ValueError('Expected the official zip')
        while chunk:=source.read(1<<20):
            if count+len(chunk)>320*2**20:
                raise ValueError('Source exceeded the material budget')
            stream.write(chunk)
            h.update(chunk)
            count+=len(chunk)
            if count%(32*2**20)==0:
                log(f'Public voucher archive {count/(2**20):.0f} MiB read; {monotonic()-start:.1f}s elapsed.')
    if count==0:
        raise ValueError('Published archive is empty')
    partial.replace(dest)
    return h.hexdigest(),count


def schema(file):
    metadata = ET.fromstring(file.read('meta.xml'))
    core = metadata.find('{*}core')
    if core is None or not core.attrib['rowType'].endswith('Occurrence'):
        raise ValueError('Official core is not an occurrence table')
    path = core.find('{*}files/{*}location').text
    indices = {f.attrib['term'].rsplit('/',1)[-1]:int(f.attrib['index']) for f in core.findall('{*}field')}
    attributes = ['kingdom','order','family','genus','scientificName','catalogNumber','occurrenceID','basisOfRecord']
    if set(attributes)-set(indices):
        raise ValueError('Missing required identity fields in official core')
    notes = sorted(set(indices)&{'occurrenceRemarks','fieldNotes','organismRemarks','verbatimLabel'})
    if not notes:
        raise ValueError('No observation notes in this official core')
    return core,path,indices,attributes,notes


def prepare(client,center):
    queries = {}
    for by,term in [('method',METHOD),('q','MEL AVH'),('q','rhzrxw'),('q','菌盖'),('q','标本形态')]:
        r=client.request('/runs?'+urlencode({by:term,'limit':50}))
        queries[term]={'total':r['total'],'ids':[row['id'] for row in r['items']]}
    if queries[METHOD]['total']:
        raise ValueError('Equivalent audit already registered')
    parent=receipt_metadata(center,PREVIOUS,('protocol.json','conclusion.json'))
    log('Center search complete. Fetching the public voucher archive with a 320 MiB cap.')
    sha,length=fetch()
    with ZipFile(OUT/RAW) as z:
        core,path,indices,attrs,notes=schema(z)
        eml_path=next((n for n in z.namelist() if n.lower().endswith('eml.xml')),None)
        eml = ET.fromstring(z.read(eml_path)) if eml_path else None
        publication = eml.findtext('.//{*}pubDate') if eml is not None else None
        title = eml.findtext('.//{*}title') if eml is not None else None
    source=dict(dataset_key=KEY,doi=DOI,publication=publication,source_title=title,url=ARCHIVE,release=BUILD,
                sha256=sha,bytes=length,license='CC BY 4.0',core=path,note_fields=notes)
    selection=dict(source=source,rules=RULES,orders=sorted(ORDERS),shapes=SHAPES,prior=parent)
    roster=[dict(case_id='mel-vouchers-1.227',dataset_key=KEY,source_sha256=sha,orders=sorted(ORDERS),basis='PreservedSpecimen')]
    write_questions(OUT/'questions.jsonl',roster)
    plan=read(PREVIOUS/'protocol.json')
    code,qsha=file_sha(SCRIPT),file_sha(OUT/'questions.jsonl')
    plan.update(title='MEL 标本采集笔记里的同部位颜色与形状',objective='用可回查实物标本编号补齐前期物种边际表缺失的联合信息。',
       principle='固定馆藏存档和条目范围，同句核对菌盖、颜色、形状和发育阶段，保留不合格原因。',
       hypothesis='同批次或标本的明确观察有助于找到独立材料，纯白灰和同阶段容量待计数。',
       alternatives='菌盖边缘或底色、跨发育阶段、褪色、合并标本、俗名歧义。',criteria=RULES['candidate']+' '+RULES['limits'],
       entrypoint_sha256=code,execution_args=[])
    plan['dataset'] |= dict(id='mel-avh-voucher-cap-open',revision=sha[:12],case_count=1,content_sha256=qsha,
        questions_file_sha256=qsha,split_manifest_sha256=digest(roster),exposure='CC BY 4.0 public preserved specimen catalogue.')
    plan['acquisition']=dict(model_id='National Herbarium of Victoria published specimen archive, CPU only',model_snapshot=digest(source),
        tokenizer_sha256=digest('none'),code_sha256=code,entrypoint_sha256=code,questions_file_sha256=qsha,inputs_sha256=sha,
        environment_sha256=digest('Python csv Darwin Core'),seed=0,precision='literal corpus fields, categorical pattern hits',
        generation={'model_forward':False},capture=dict(layers=['field voucher'],readouts=['catalog ID','cap colour','cap shape','stage'],boundary=RULES['identity']))
    plan['analysis']=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(selection),selection=selection,
        required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    check=client.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Same material and analysis already archived')
    reg=client.start(check,RUN,'new_acquisition','首次筛查公开实物 voucher 的同句同部位白灰形态。','')
    if reg['plan_sha']!=digest(plan) or reg['preflight_id']!=check['preflight_id']:
        raise ValueError('Unexpected registration')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'registration.json',reg)
    save(OUT/'centre-search.json',dict(queries=queries,prior=parent,source=source))


def clauses(note):
    for x in CAP.finditer(note):
        tail=note[x.end():x.end()+220]
        stop=BOUNDARY.search(tail)
        segment=tail[:stop.start()] if stop else tail
        colours={n.casefold().replace('grey','gray') for n in NEUTRALS.findall(segment)}
        shapes={key for key,pattern in SHAPES.items() if re.search(r'\b(?:'+pattern+r')\b',segment,re.I)}
        if not colours or not shapes:
            continue
        ages={n.casefold() for n in STAGE.findall(segment)}
        flags=[]
        if len(colours)!=1 or len(shapes)!=1 or len(ages)>1:
            flags.append('multiple_colour_shape_or_stage_values')
        if OTHER_COLOUR.search(segment): flags.append('additional_non_neutral_colour')
        if SUBREGION.search(segment): flags.append('only_subpart_or_multiple_cap_zones_possible')
        if VARIANT.search(segment): flags.append('colour_or_shape_depends_on_time_or_treatment')
        if not ages: flags.append('no_explicit_stage_in_clause')
        yield dict(colours=sorted(colours),shapes=sorted(shapes),stage=sorted(ages),flags=flags,
                   clause_sha256=sha256((x[0]+segment).encode()).hexdigest())


def analyse():
    source=read(OUT/'protocol.json')['analysis']['selection']['source']
    if file_sha(OUT/RAW)!=source['sha256']:
        raise ValueError('Frozen catalogue bytes changed')
    rows=[]
    counts=Counter()
    start=monotonic()
    with ZipFile(OUT/RAW) as z:
        core,path,idx,attrs,notes=schema(z)
        delim=core.attrib.get('fieldsTerminatedBy',r'\t').replace(r'\t','\t')
        q=core.attrib.get('fieldsEnclosedBy','')
        read_opts={'delimiter':delim,'quotechar':q or None}
        if not q:
            read_opts['quoting']=csv.QUOTE_NONE
        csv.field_size_limit(2*2**20)
        with TextIOWrapper(z.open(path),encoding=core.attrib.get('encoding','UTF-8'),newline='') as stream:
            reader=csv.reader(stream,**read_opts)
            for _ in range(int(core.attrib.get('ignoreHeaderLines','0'))):
                next(reader)
            needed=max(idx[k] for k in attrs+notes)
            for item in reader:
                counts['source_rows']+=1
                if counts['source_rows']%150000==0:
                    log(f'Checked {counts["source_rows"]:,} source records; {len(rows)} same-clause candidates; {monotonic()-start:.1f}s elapsed.')
                if len(item)<=needed:
                    counts['unreadable_field_count']+=1
                    continue
                if item[idx['kingdom']].casefold()!='fungi' or item[idx['basisOfRecord']].casefold()!='preservedspecimen':
                    continue
                counts['preserved_fungi']+=1
                fields={key:item[idx[key]].strip() for key in attrs}
                if fields['order'] not in ORDERS:
                    continue
                counts['eligible_orders']+=1
                if not all(fields[k] for k in ('catalogNumber','occurrenceID','genus','scientificName','family')):
                    counts['incomplete_identity']+=1
                    continue
                hits=[]
                for n in notes:
                    text=item[idx[n]]
                    hits.extend(v | {'field':n} for v in clauses(text))
                if hits:
                    catalogue=fields['catalogNumber']
                    rows.append(fields | {'case_id':digest([catalogue,fields['occurrenceID']])[:24],'cap_clauses':hits})
    flags=Counter(f for r in rows for h in r['cap_clauses'] for f in h['flags'])
    scoped={}
    for row in rows:
        vote={(h['colours'][0],h['shapes'][0],h['stage'][0]) for h in row['cap_clauses'] if not h['flags']}
        row['strict_stage_candidate']=len(vote)==1 and all(not h['flags'] for h in row['cap_clauses'])
        if row['strict_stage_candidate']:
            scoped[row['case_id']]=next(iter(vote))
    joined=defaultdict(lambda:defaultdict(set))
    for row in rows:
        if row['case_id'] in scoped and row['scientificName'].split()[:1]==[row['genus']] and len(row['scientificName'].split())>=2:
            hue,shape,age=scoped[row['case_id']]
            joined[row['scientificName'],shape,age][hue].add(row['catalogNumber'])
    matches=[dict(species=name,shape=s,stage=a,white=sorted(group['white']),gray=sorted(group['gray']))
             for (name,s,a),group in joined.items() if group['white'] and group['gray'] and len(group['white']|group['gray'])>1]
    write_questions(OUT/'case_results.jsonl',rows or [dict(case_id='no-matched-cap-clause',status='no candidate under frozen pattern')])
    save(OUT/'stage-pairs.json',matches)
    save(OUT/'conclusion.json',dict(counts=counts,same_clause_vouchers=len(rows),flag_counts=flags,
        vouchers_any_single_hue_single_shape=sum(any(not (set(h['flags'])-{'no_explicit_stage_in_clause'}) for h in r['cap_clauses']) for r in rows),
        strict_stage_vouchers=len(scoped),strict_stage_families=dict(Counter(r['family'] for r in rows if r['case_id'] in scoped)),
        pairs_same_species_shape_stage=len(matches),verified_new_independent_model_competition_families=0,gpu_seconds=0))
    log(f'Finished {counts["source_rows"]:,} records. {len(rows)} same-clause candidates, {len(scoped)} with explicit stage.')


def main():
    checked_dir(OUT,440*2**20,operation='公开馆藏标本的白灰与菌盖形态检查')
    archive,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive,center)
    if not (OUT/'conclusion.json').exists():
        analyse()
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
           'conclusion.json':'results','runtime.log':'log','stage-pairs.json':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    files[SCRIPT.name]='script'
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(RUN,manifest,'completed','馆藏标本编号的同部位白灰形状和发育记录筛查。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
