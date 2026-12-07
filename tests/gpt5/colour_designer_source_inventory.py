"""Inventory public pinned designer colorizations as a discovery-only material lead."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote, urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
from white_source_competition_capacity import OUT as COMPETITION, FIELD, CARDS
from white_source_shape_field_preflight import lines


OUT = FIELD.parent/'colour_designer_source_inventory_v1'
THINGS = FIELD.parent/'normed_object_names_v1'
SCRIPT = Path(__file__)
METHOD = 'public-designer-colour-metadata-and-physical-noun-inventory.v1'
RUN = 'public-designer-colour-metadata-and-physical-noun-inventory-v1'
COMMIT = 'cb282f3abb643187f45e3d5f53eebf564bdf9d79'
DATASET = 'ColorConceptBench/ColorConceptBench'
RELEASE = f'https://huggingface.co/datasets/{DATASET}/resolve/{COMMIT}/'
TREE = f'https://huggingface.co/api/datasets/{DATASET}/tree/{COMMIT}/uw71_distribution_by_category/'
CATEGORIES = ('animal','building','food','fruit','landscape','plant','vegetables')
SOURCES = {'dataset':f'https://huggingface.co/datasets/{DATASET}','paper':'https://arxiv.org/html/2601.16836v4',
           'canonical_colour':'https://arxiv.org/html/2609.09124v1#A1',
           'visual_counterfact':'https://aclanthology.org/2025.emnlp-main.1262/',
           'nei_image_statistics':'https://neidatacommons.nei.nih.gov/perception-cognition-and-action/object-color-statistics'}
RULES = {
    'scope':'Designer sketch-color histograms are a discovery lead for competing shades. They are separate from name-only typical-color votes and independent physical shape ground truth, neither of which is established by these metadata.',
    'match':'Use exact English normalized concept name to exactly one previously archived THINGS synset. Exclude landscape from the physical-object pilot. Exclude exact names and THINGS synset equivalents of the 48 opened white and 24 intervened card families. This is only a scoped overlap screen, not a novel family certificate.',
    'pilot':'After metadata lineage freeze, sample up to eight surviving labels per category by ascending SHA256 of commit and label. Load only the pinned text histograms; no images. All other candidate labels remain metadata-only.',
    'colour_proxy':'In CIELAB prototype bins define neutral as chroma <=12; light neutral white L>=85, mid neutral gray 35<=L<85, dark neutral below 35. Summed palette mass is descriptive; threshold for a mixed neutral sketch is white and gray >=.15 each. No name-only answers, model-logit margins, or whole-object morphology are inferred.',
    'license':'Author release states CC BY 4.0. Keep original citation, file identity metadata and method. Metadata returns no independent external shape references.',
}


def normalize(value):
    return ' '.join(re.findall(r'[a-z]+',value.casefold()))


def get(url,maximum=4*2**20):
    with urlopen(url,timeout=20) as response:
        raw = response.read(maximum+1)
        if len(raw)>maximum:
            raise ValueError('Public text asset exceeds its read budget')
        return raw


def receipt_metadata(center,folder,names):
    saved = read(folder/'server-receipt.json')
    body = {k:v for k,v in saved.items() if k not in ('receipt_sha256','readback_verified')}
    if saved['archive_state']!='server_verified' or not saved['readback_verified'] or digest(body)!=saved['receipt_sha256']:
        raise ValueError('Local verified receipt is invalid')
    selected = {r['name']:r['sha256'] for r in saved['artifacts'] if r['name'] in names and r['availability']=='uploaded'}
    if set(selected)!=set(names) or any(file_sha(folder/n)!=h for n,h in selected.items()):
        raise ValueError('Local material differs from previously verified bytes')
    proof = {'run_id':saved['run_id'],'historical_receipt_sha256':saved['receipt_sha256'],'files':selected}
    endpoint = center.origin+'/api/test-archive/runs/'+saved['run_id']+'/receipt?verify=false'
    try:
        with center.http.open(Request(endpoint,headers=center.auth),timeout=25) as response:
            live = json.load(response)
    except HTTPError as error:
        if error.code==404 and folder==THINGS:
            return proof | {'status':'historical_local_verified_current_center_404'}
        raise
    if live['receipt_sha256']!=saved['receipt_sha256'] or live['archive_state']!='server_verified':
        raise ValueError('Current manifest does not match prior verified material')
    return proof | {'status':'current_center_verified','current_receipt_sha256':live['receipt_sha256']}


def prepare(archive,center):
    queries = {}
    for field,term in (('method',METHOD),('q','ColorConceptBench'),('q','Visual CounterFact'),('q','2609.09124'),('q','Object Colors Statistics')):
        page = archive.request('/runs?'+urlencode({field:term,'limit':100}))
        if page['total']!=len(page['items']):
            raise ValueError('Truncated source search')
        queries[term] = [r['id'] for r in page['items']]
    if queries[METHOD]:
        raise ValueError('Exact inventory already registered')
    print('Deduplicated center records; checking previously verified receipt metadata and local source slices.',flush=True)
    proofs = {'identity':receipt_metadata(center,THINGS,('questions.jsonl',)),
              'white':receipt_metadata(center,FIELD,('questions.jsonl',)),
              'cards':receipt_metadata(center,CARDS,('questions.jsonl',)),
              'competition':receipt_metadata(center,COMPETITION,('conclusion.json','protocol.json'))}
    if any(proofs[k]['status']!='current_center_verified' for k in ('white','cards','competition')):
        raise ValueError('One or more current exposure parents are unavailable')
    # The published identity crosswalk is an archived naming reference here, not a new response source.
    if proofs['identity']['status'] not in ('current_center_verified','historical_local_verified_current_center_404'):
        raise ValueError('Published identity reference does not verify')
    print('Exposure metadata checked. Fetching only pinned public text assets.',flush=True)
    for source,name in (('metadata.csv','source-metadata.csv'),('UW71lab.csv','source-palette.csv'),('README.md','source-readme.md')):
        (OUT/name).write_bytes(get(RELEASE+source))
    metadata = list(csv.DictReader(io.StringIO((OUT/'source-metadata.csv').read_text(encoding='utf-8-sig'))))
    by = Counter((r['category'],r['label']) for r in metadata)
    if len(metadata)!=6584 or len(by)!=1281 or set(c for c,_ in by)!=set(CATEGORIES):
        raise ValueError('Pinned release counts differ from the author metadata')
    things = defaultdict(set)
    for row in lines(THINGS/'questions.jsonl'):
        things[normalize(row['name'])].add(row['synset'])
    exposure = {normalize(q['noun']) for q in lines(FIELD/'questions.jsonl')}
    exposure.update(normalize(q['family']) for q in lines(CARDS/'questions.jsonl'))
    synsets = set().union(*(things[q] for q in exposure))
    inventories = {c:json.loads(get(TREE+c)) for c in CATEGORIES}
    all_paths = {c:defaultdict(list) for c in CATEGORIES}
    for cat,items in inventories.items():
        suffix = '_uw71_distribution.json'
        for item in items:
            source = item['path']
            name = source.rsplit('/',1)[-1]
            if item['type']=='file' and name.endswith(suffix):
                all_paths[cat][normalize(name.removesuffix(suffix))].append(source)
    rows = []
    for (cat,concept),n_sketches in sorted(by.items()):
        key = normalize(concept)
        senses = sorted(things[key])
        paths = all_paths[cat][key]
        exclusion = []
        if cat=='landscape': exclusion.append('landscape_not_in_physical_object_pilot')
        if len(senses)!=1: exclusion.append('no_single_exact_things_synset')
        if key in exposure or set(senses)&synsets: exclusion.append('opened_white_or_card_identity')
        if len(paths)!=1: exclusion.append('no_unique_pinned_histogram_path')
        rows.append({'case_id':digest([cat,concept])[:20],'category':cat,'concept':concept,'sketch_count':n_sketches,
                     'things_synsets':senses,'histogram_paths':paths,'exclusion':exclusion,'selected_for_visual_pilot':False})
    for cat in CATEGORIES:
        candidates = [row for row in rows if row['category']==cat and not row['exclusion']]
        candidates.sort(key=lambda r:sha256((COMMIT+'/'+r['concept']).encode()).hexdigest())
        for row in candidates[:8]:
            row['selected_for_visual_pilot'] = True
    write_questions(OUT/'questions.jsonl',rows)
    save(OUT/'source-directory-index.json',inventories)
    controls = {name:file_sha(OUT/name) for name in ('source-metadata.csv','source-palette.csv','source-readme.md','source-directory-index.json')}
    save(OUT/'centre-search.json',{'queries':queries,'verified_parents':proofs})
    sha = file_sha(OUT/'questions.jsonl')
    code = file_sha(SCRIPT)
    plan = read(COMPETITION/'protocol.json')
    plan.update(title='设计师公开配色材料的物名家族与白灰竞争色候补',
                objective='核实公开色谱是否能在不使用封存材料时提供新实验证据来源。',
                principle='固定发布版本，核对物名身份和旧题暴露，用 CIELAB 色谱作为发现候补。',
                hypothesis='色谱提供与自由答色不同的探索维度，无法自行提供独立实物形状标签。',
                alternatives='画稿语义、抽象修饰、名词多义或所画实例偏离真实典型色。',
                criteria='冻结完整元数据和有限视觉样本；分别登记同义暴露、形状、实际答色竞争的缺件。',
                entrypoint_sha256=code,execution_args=[])
    plan['dataset'] |= {'id':'designer-colour-concepts-pinned-open','revision':COMMIT,'case_count':len(rows),
                       'content_sha256':sha,'questions_file_sha256':sha,'split_manifest_sha256':digest(rows),
                       'exposure':'Public designer sketch color metadata, no protected Qwen runs read.'}
    plan['acquisition'] = {'model_id':'ColorConceptBench official metadata and previously catalogued THINGS identities; CPU only',
        'model_snapshot':digest([DATASET,COMMIT,controls]),'tokenizer_sha256':digest('no model tokenizer'),
        'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':sha,'inputs_sha256':digest(controls),
        'environment_sha256':digest(['Python','CPU','CIELAB']), 'seed':0,'precision':'text metadata and float64',
        'generation':{'model_forward':False},'capture':{'layers':['public source'],'readouts':['English label','UW71 histogram'],
            'boundary':'Pinned official author data; no image or anonymous individual data fetched.'}}
    selection = {'commit':COMMIT,'rules':RULES,'sources':SOURCES,'controls':controls,'parents':proofs}
    plan['analysis'] = {'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(selection),'selection':selection,
                        'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    check = archive.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Same material acquisition and analysis already recorded')
    run = archive.start(check,RUN,'new_acquisition','首次核验该官方的配色研究数据；仅登记视觉发现材料和来源缺件。','')
    if run['preflight_id']!=check['preflight_id'] or run['plan_sha']!=digest(plan):
        raise ValueError('Registered source scope differs')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    save(OUT/'registration.json',run)


def analyse():
    rows = lines(OUT/'questions.jsonl')
    x = np.loadtxt(OUT/'source-palette.csv',delimiter=',')
    if x.shape!=(71,3) or not np.isfinite(x).all():
        raise ValueError('Pinned palette geometry has changed')
    neutral = np.linalg.norm(x[:,1:],axis=1)<=12
    white = neutral&(x[:,0]>=85)
    gray = neutral&(x[:,0]>=35)&(x[:,0]<85)
    features = [row for row in rows if row['selected_for_visual_pilot']]
    data = []
    def case(row):
        path, = row['histogram_paths']
        raw = get(RELEASE+quote(path,safe='/'),maximum=65536)
        doc = json.loads(raw)
        if normalize(doc['concept'])!=normalize(row['concept']):
            raise ValueError('Source histogram concept disagrees with its index')
        histogram = np.asarray(doc['uw71_distribution'],dtype=np.float64)
        if histogram.shape!=(71,) or not np.isfinite(histogram).all() or np.any(histogram<0) or histogram.sum()<=0:
            raise ValueError('Histogram is invalid')
        histogram /= histogram.sum()
        w,g = float(histogram[white].sum()),float(histogram[gray].sum())
        return row | {'source_sha256':sha256(raw).hexdigest(),'visual_white_mass':w,'visual_gray_mass':g,
                      'mixed_neutrals':min(w,g)>=.15,'independent_shape_truth':None,'name_only_votes':None,'model_logit_competition':None,
                      'source_histogram':doc}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i,entry in enumerate(workers.map(case,features),1):
            data.append(entry)
            if i%6==0 or i==len(features):
                message = f'Public histogram progress {i}/{len(features)}; no images or model execution.'
                print(message,flush=True)
                with (OUT/'runtime.log').open('a',encoding='utf-8') as log:
                    print(message,file=log,flush=True)
    save(OUT/'case_results.json',{'visual_pilot':data,'full_label_count':len(rows)})
    save(OUT/'conclusion.json',{'open_visual_labels':len(rows),'scope_screen_passed':sum(not r['exclusion'] for r in rows),
         'scope_screen_by_category':dict(Counter(r['category'] for r in rows if not r['exclusion'])),
         'pilot_histograms':len(data),'mixed_visual_white_gray':sum(r['mixed_neutrals'] for r in data),
         'possible_candidate_material_only':True,'verified_new_families_with_external_truth_and_competition':0,'new_gpu_seconds':0})


def main():
    checked_dir(OUT,128*2**20,operation='公开设计师配色与候补物名材料容量')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive,center)
    if not (OUT/'conclusion.json').is_file():
        analyse()
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',SCRIPT.name:'script','runtime.log':'log'}
    files.update(dict.fromkeys(('registration.json','preflight.json','centre-search.json','source-directory-index.json',
                          'source-metadata.csv','source-palette.csv','source-readme.md'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    rp = OUT/'server-receipt.json'
    receipt = read(rp) if rp.is_file() else archive.submit(RUN,manifest,'completed','新增公开设计师配色候补，限制在视觉资料；无独立模型确认。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
