"""Audit published primary mushroom cap colour and shape metadata for materials."""

from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode

from colour_designer_source_inventory import get, normalize, receipt_metadata
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
from white_source_competition_capacity import CARDS, FIELD, OUT as COMPETITION
from white_source_shape_field_preflight import lines


OUT = FIELD.parent / 'white_cap_morphology_source_v1'
SCRIPT = Path(__file__)
METHOD = 'qwen14-white-cap-morphology-source.v1'
RUN = 'qwen14-white-cap-morphology-source-v1'
COMMIT = '85201d1c7755929f8a183ea514f3809abbcf0fb1'
REPO = 'https://github.com/ghattab/secondarydata'
RAW = f'https://raw.githubusercontent.com/ghattab/secondarydata/{COMMIT}/PrimaryData/primary_data_edited.csv'
SOURCE_HASH = '3b17b673a568cb0c9181f6c8dfcbaf73c5697da32a7a9a73ee635668f0992b6d'
PAPER = 'https://doi.org/10.1038/s41598-021-87602-3'
COLOURS = dict(zip('nbgrpuewylok',('brown','buff','gray','green','pink','purple','red','white','yellow','blue','orange','black')))
SHAPES = dict(zip('bcxfspo',('bell','conical','convex','flat','sunken','spherical','other')))
COLOUR_CUES = frozenset((*COLOURS.values(), 'grey','grayish','greyish','whitish','ivory','cream','silver','ashy',
                        'ashen','pale','dark','snowy','charcoal','chalky','yellowish','brownish','bluish'))
RULES = {
    'source':'Primary field-guide species descriptions only, CC BY 4.0 by Wagner, Heider and Hattab. Keep the English name, source taxon family and independent sets of cap-colour and cap-shape values; not the simulated secondary dataset. No individual specimen identifier, stage, region, joint event label, frequencies, scientific-name crosswalk or name-only human votes are supplied by these four fields.',
    'exposure':'Exclude exact normalized name overlaps of the earlier 48 white families and 24 card families plus exact generic terms mushroom and fungus. This screen does not establish synonym, genus or wider historical novelty. Match families by the source label, not an inferred genus.',
    'same_species':'A visual lead requires gray and white in the marginal cap-colour set, one known non-other cap shape, no exact exposure or colour words in the name. Additional colours are retained and counted separately. A single marginal shape value does not establish age-matched joint colour and shape measurements or answer frequency.',
    'pair':'A second visual lead consists of two species from the same source family, exact same singleton known cap-shape code, distinct names, singleton white vs singleton gray, without exact exposure or colour cues. Report all pairs and number of source families, not independent pairs if they share a species or family. No Qwen tokenizer or new execution in this audit.',
    'admissibility':'No new family enters the original no-archive gate without independent same-part scoped factual evidence, exact identity/exposure and token alignment, and model behavior measured after freeze. These source records alone cannot establish the conjunction or estimate competition.',
}


def codes(value, meanings):
    value = value.strip()
    if not re.fullmatch(r'\[[a-z]?(?:\s*,\s*[a-z])*\]|[a-z]',value):
        raise ValueError(f'Unrecognized metadata syntax {value!r}')
    result = sorted(set(re.findall('[a-z]',value)))
    if any(code not in meanings for code in result):
        raise ValueError(f'Unrecognized published trait code {value!r}')
    return result


def log(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream,flush=True)


def prepare(client, center):
    query = {}
    for field,term in [('method',METHOD),('q','ghattab'),('q','菌盖'),('q','mushroom'),('q','87602')]:
        page = client.request('/runs?'+urlencode({field:term,'limit':50}))
        query[term] = {'total':page['total'],'ids':[r['id'] for r in page['items']]}
    if query[METHOD]['total']:
        raise ValueError('Identical source audit already registered')
    proofs = {'white':receipt_metadata(center,FIELD,('questions.jsonl',)),
              'cards':receipt_metadata(center,CARDS,('questions.jsonl',)),
              'competition':receipt_metadata(center,COMPETITION,('conclusion.json','protocol.json'))}
    if any(row['status']!='current_center_verified' for row in proofs.values()):
        raise ValueError('Exposure provenance could not be verified')
    log('Searched center and verified three open exposure parents. Retrieving pinned author metadata.')
    source = get(RAW,maximum=65536)
    from hashlib import sha256
    if sha256(source).hexdigest()!=SOURCE_HASH:
        raise ValueError('Source bytes are not the pinned version')
    data = source.decode('utf-8-sig')
    delim = ';' if ';' in data.splitlines()[0] else ','
    all_rows = list(csv.DictReader(io.StringIO(data),delimiter=delim))
    exposure = {normalize(q['noun']) for q in lines(FIELD/'questions.jsonl')}
    exposure.update(normalize(q['family']) for q in lines(CARDS/'questions.jsonl'))
    exposure.update(('mushroom','fungus','toadstool'))
    rows = []
    for number,row in enumerate(all_rows,1):
        name, family = row['name'].strip(),row['family'].strip()
        key = normalize(name)
        rows.append(dict(case_id=f'cap-{number:03}',source_row=number,name=name,source_family=family,
            named_parts='cap',cap_colours=codes(row['cap-color'],COLOURS),cap_shapes=codes(row['cap-shape'],SHAPES),
            exact_open_exposure=key in exposure,colour_cue=sorted(set(key.split())&COLOUR_CUES)))
    if len(rows)!=173 or any(not r['name'] or not r['source_family'] for r in rows):
        raise ValueError('Published source roster differs')
    write_questions(OUT/'questions.jsonl',rows)
    sha = file_sha(OUT/'questions.jsonl')
    code = file_sha(SCRIPT)
    plan = read(COMPETITION/'protocol.json')
    source_id = dict(repository=REPO, commit=COMMIT, archive_url=RAW, raw_sha256=SOURCE_HASH,
                     paper=PAPER, license='CC BY 4.0', credited_authors='Dennis Wagner, Dominik Heider, Georges Hattab',
                     columns=['family','name','cap-shape','cap-color'])
    selection = dict(source=source_id, rules=RULES, parents=proofs, shapes=SHAPES, colours=COLOURS)
    plan.update(title='公开物种手册的白灰菌盖与形状材料容量',objective='查核实物属性来源能否补足同部位白灰和形状对照。',
                principle='分开检查同物种的颜色集合、形状集合及同科异色配对，登记联合标签缺件。',
                hypothesis='来源可能提供额外实体和外部形态参照，能否作为行为发现题取决于联合属性依据与词义。',
                alternatives='不同成熟阶段、颜色词泄露、物种俗名歧义、相关物种或集合边际不能配对。',
                criteria=RULES['admissibility'],entrypoint_sha256=code,execution_args=[])
    plan['dataset'] |= dict(id='primary-cap-morphology-pinned-open',revision=COMMIT,case_count=len(rows),
                       content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(rows),
                       exposure='Public primary metadata and exact overlap with prior open white panels only.')
    plan['acquisition'] = dict(model_id='Published field-guide morphology metadata, CPU only',
        model_snapshot=digest(source_id),tokenizer_sha256=digest('none'),code_sha256=code,entrypoint_sha256=code,
        questions_file_sha256=sha,inputs_sha256=SOURCE_HASH,environment_sha256=digest('Python text CSV, CPU'),seed=0,
        precision='literal categorical sets',generation={'model_forward':False},
        capture=dict(layers=['primary source'],readouts=['cap colour and shape','English name','source taxon family'],
                     boundary='Four author metadata fields only. No specimen or photo inferred.'))
    plan['analysis'] = dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(selection),selection=selection,
                            required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    preflight = client.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Equivalent source audit already exists')
    reg = client.start(preflight,RUN,'new_acquisition','新独立资料源的属性粒度与材料容量核验，零 GPU。','')
    if reg['preflight_id']!=preflight['preflight_id'] or reg['plan_sha']!=digest(plan):
        raise ValueError('Source registration identity mismatch')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',preflight)
    save(OUT/'centre-search.json',dict(queries=query,parents=proofs))
    save(OUT/'registration.json',reg)


def analyse():
    rows = lines(OUT/'questions.jsonl')
    singles = defaultdict(lambda: {'w':[],'g':[]})
    for row in rows:
        c, s = row['cap_colours'], row['cap_shapes']
        both = {'w','g'}.issubset(c)
        shape = len(s)==1 and s[0]!='o'
        name_clear = not row['colour_cue'] and not row['exact_open_exposure']
        row.update(gray_white_in_marginal_set=both,single_known_shape=shape,
                   dual_colour_visual_lead=both and shape and name_clear,
                   individual_same_stage_observation=None,independent_typical_colour_votes=None,
                   taxonomy_aliases_verified=False,model_competition_measured=False)
        if shape and name_clear and c in (['w'],['g']):
            singles[row['source_family'],s[0]][c[0]].append(row['case_id'])
    leads = [r for r in rows if r['dual_colour_visual_lead']]
    pairs = [dict(source_family=f,shape=SHAPES[s],white_id=w,gray_id=g)
             for (f,s), side in sorted(singles.items()) for w in side['w'] for g in side['g']]
    save(OUT/'paired-leads.json',pairs)
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(rows=len(rows),families=len({r['source_family'] for r in rows}),
        gray_white_marginal_rows=sum(r['gray_white_in_marginal_set'] for r in rows),
        dual_marginal_exact_two_neutrals=sum(r['cap_colours']==['g','w'] for r in rows),
        single_known_shape_rows=sum(r['single_known_shape'] for r in rows),
        exact_open_name_overlaps=sum(r['exact_open_exposure'] for r in rows),
        colour_name_cues=sum(bool(r['colour_cue']) for r in rows),dual_colour_visual_leads=len(leads),
        leads_by_family=dict(Counter(r['source_family'] for r in leads)),
        lead_ids=[r['case_id'] for r in leads],singleton_cross_species_pairs=len(pairs),
        pair_families=len({r['source_family'] for r in pairs}),verified_independent_competition_families=0,gpu_seconds=0))
    log(f'Audited {len(rows)}/{len(rows)} published primary entries; {len(leads)} dual-colour and {len(pairs)} paired visual leads.')


def main():
    checked_dir(OUT,32*2**20,operation='公开物种手册的白灰菌盖材料')
    client, center = Client(CENTER,token_file=TOKEN_FILE), Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client,center)
    if not (OUT/'conclusion.json').exists():
        analyse()
    files = {'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
             'conclusion.json':'results','runtime.log':'log','paired-leads.json':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    files[SCRIPT.name]='script'
    manifest = OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt = read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','逐物菌盖白灰和形状字段的正式资料容量核验。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
