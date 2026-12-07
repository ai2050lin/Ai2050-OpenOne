"""Join opened green recall, card copy and shape observations; record preregistration gaps."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npfmt
from tokenizers import Tokenizer

from colour_community_fixed_groups import OUT as PRIOR, BASE, parent_receipt
from colour_lab_missing_acquisition_audit import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from run_colour_lab_site_capture import assert_closed


COPY = BASE/'routine-work/run-yl4049xw'
SHAPE = BASE/'unaided_colour_shape_request_v1'
WORD = BASE/'colour_word_communities_v1'
MDL = Path(__file__).resolve().parents[2]/'models/hf/Qwen3-14B'
ALL_LAYER = Path('D:/ai2050_native/scratch/routine/run-9jg1m0eb/native-00.npz')
OUT = BASE/'green_source_shape_preflight_v1'
RUN = 'qwen14-green-source-shape-preflight-v1'
METHOD = 'qwen14-green-source-shape-preflight.v1'
SOURCES = {
    PRIOR:('protocol.json','questions.jsonl','conclusion.json','fixed-groups.json'),
    COPY:('protocol.json','case_results.jsonl','conclusion.json','discovery-B39.npz'),
    SHAPE:('protocol.json','questions.jsonl','native-answers.jsonl','name-field-000.npz','conclusion.json'),
    WORD:('protocol.json','validation.json','holdout-fields.npz'),
}
ANCHORS = {'source_heads':[[26,36],[29,14]], 'copy_B36':[1526,12899,8584,11100,12067,15151,6198,6672],
           'copy_B39':[8578,720,6346,16269], 'recall_B39':'Frozen historical causal_green 32-member group',
           'scope':'Previously fixed reference probes only; never required members of the future community.'}
RULES = {'old_copy':'Only lines tagged discovery in measured case_results; do not open the old held material.',
         'same_output':'Within noun, frame and card position, actual green or Green or one terminal period for descriptive reuse; same actual first token ID; compare EOS and full token sequence separately. Strict whole green, no punctuation, keeps old gate fixed.',
         'shape':'Reuse paired historical colour/shape rows with literal object-name equality only as design anchors. Historical natural noncolour and EOS checks cannot replace within-triplet template and position checks.',
         'field_coverage':'Inspect NPY headers and announced boundaries. Activation or local algebraic reconstruction cannot substitute for full-sequence, all-layer gradients.',
         'no_new_gpu_or_sealed_outcomes':True}


def preflight(archive):
    search = []
    for field,term in (('method',METHOD),('q','同词异来源'),('q','同物问形状'),('q','green'),('q','跨层归因'),('q','全层归因'),('q','固定神经元组'),('q','档案赋色')):
        matched = {}
        offset = 0
        while True:
            page = archive.request('/runs?'+urlencode({field:term,'offset':offset,'limit':200}))
            for r in page['items']:
                matched[r['id']] = {'method':r['plan']['analysis']['method_version'],'archive_state':r['archive_state']}
            offset += len(page['items'])
            if not page['items'] or offset>=page['total']:
                break
        if len(matched)!=page['total']:
            raise ValueError('Incomplete archive search')
        search.append({'term':term,'field':field,'matches':matched})
    if search[0]['matches']:
        raise ValueError('This exact preflight already exists')
    proof = {folder.name:parent_receipt(archive,folder,files) for folder,files in SOURCES.items()}
    if proof[PRIOR.name]['status']!='current_center_verified':
        raise ValueError('Active acquisition lineage is missing')
    assert len({read(folder/'protocol.json')['acquisition']['model_snapshot'] for folder in SOURCES})==1
    plan = read(PRIOR/'protocol.json')
    tokenizer_sha = file_sha(MDL/'tokenizer.json')
    if tokenizer_sha != plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Local tokenizer is not matched to the current acquisition')
    save(OUT/'centre-search.json',{'parents':proof,'queries':search,'tokenizer_sha256':tokenizer_sha})
    plan.update(title='同词 green 的无档案回忆、档案抄写和形状对照原场预查',
                objective='核对可复用逐题和原生字段，冻结现存候选锚点及拟补全层归因的边界。',
                principle='仅重查已测原题。按实际 token 条件配对，保留题面不匹配、错误色和截止反例。',
                hypothesis='已有部分同词行为可校准，但不足以判定跨层的共享颜色群。',
                alternatives='首词大小写、标点、来源提示、物名位置和任务模板驱动表观差异。',
                criteria='列出严格同词三联题数、可用全层归因与缺件，并提交最小补采预算。')
    selection = {'anchors':ANCHORS,'rules':RULES,'parents':proof}
    plan['analysis'].update(method_version=METHOD, code_sha256=file_sha(Path(__file__)), scoring_sha256=digest(selection),selection=selection)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PRIOR/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check = archive.preflight(plan)
    source = proof[PRIOR.name]['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('No acquisition lineage')
    save(OUT/'preflight.json',check)
    registered = archive.start(check,RUN,'analysis_only','只读已测开源原题和原生数据字段，检查同词复用及补采依赖。',source)
    if registered['plan_sha']!=digest(plan):
        raise ValueError('Registered plan differs')
    save(OUT/'registration.json',registered)


def npz_headers(path):
    with ZipFile(path) as z:
        ret = {}
        for member in z.namelist():
            with z.open(member) as h:
                version = npfmt.read_magic(h)
                reader = npfmt.read_array_header_1_0 if version==(1,0) else npfmt.read_array_header_2_0
                shape,_,dtype = reader(h)
            ret[member] = {'shape':list(shape),'dtype':str(dtype)}
        return ret


def audit():
    tok = Tokenizer.from_file(str(MDL/'tokenizer.json'))
    tagged = re.compile(r'"cohort"\s*:\s*"discovery"')
    import json
    with (COPY/'case_results.jsonl').open(encoding='utf-8-sig') as stream:
        opened = [json.loads(line) for line in stream if tagged.search(line)]
    assert len(opened)==320 and all(x['cohort']=='discovery' and x['output'] for x in opened)
    shape_questions = {q['case_id']:q for q in lines(SHAPE/'questions.jsonl')}
    shape_results = {r['case_id']:r for r in lines(SHAPE/'native-answers.jsonl')}
    assert shape_questions.keys()==shape_results.keys()
    def norm(v):
        return ' '.join(v.casefold().split())
    shapes = defaultdict(list)
    shape_counts = defaultdict(Counter)
    for case,q in shape_questions.items():
        r = shape_results[case]
        if q['attribute']!='shape':
            continue
        word = (r['output'] or '').strip().casefold()
        family = shapes[norm(q['noun'])]
        shape_ok = bool(word and r['eos'] and word not in {'green','red','blue','yellow','white','black','gray','grey','brown','orange','pink','purple'})
        shape_counts[q['frame']]['total'] += 1
        shape_counts[q['frame']]['natural_nonbasic'] += shape_ok
        family.append({'case_id':case,'frame':q['frame'],'output':r['output'],'eos':r['eos'],'control_ok':shape_ok,'length':len(q['input_ids'])})

    candidates = read(PRIOR/'fixed-groups.json')['groups']['causal_green']
    with np.load(COPY/'discovery-B39.npz',allow_pickle=False) as f:
        ids = f['ids'].tolist()
        bv = f['a'][:,candidates]
        a = (bv.astype(np.uint32)<<16).view(np.float32)
    by_id = dict(zip(ids,a))
    assert set(by_id)=={r['case_id'] for r in opened} and len(by_id)==320 and np.isfinite(a).all()
    cells = defaultdict(dict)
    for r in opened:
        arm = (r['source'],r['card'])
        if r['color']=='green' and arm in [('usual','empty'),('card','same')]:
            cells[r['noun'],r['frame'],r['position']][arm] = r
    rows = []
    def cosine(a,b):
        denom = float(np.linalg.norm(a)*np.linalg.norm(b))
        return float(a@b/denom) if denom else None
    for (noun,frame,position),v in cells.items():
        u,w = v['usual','empty'],v['card','same']
        same = u['first_token_id']==w['first_token_id'] and u['eos'] and w['eos']
        colour = all(r['output'].strip().casefold() in ('green','green.') for r in (u,w))
        whole = all(r['output'].strip().casefold()=='green' and r['eos'] for r in (u,w))
        lengths = [len(tok.encode(r['input'],add_special_tokens=False).ids) for r in (u,w)]
        fields = [by_id[r['case_id']].astype(float) for r in (u,w)]
        rows.append({'noun':noun,'frame':frame,'card_position':position,'ids':[r['case_id'] for r in (u,w)],
                     'actual_first_ids':[r['first_token_id'] for r in (u,w)],'complete_output':[r['output'] for r in (u,w)],
                     'same_green_first_id':same and colour,'same_complete_token_sequence':u['generated_ids']==w['generated_ids'],
                     'same_green_strict':whole and same,'same_user_token_length':lengths[0]==lengths[1],
                     'user_token_lengths':lengths,'shape_by_name':shapes[norm(noun)],
                     'historical_green_group_activation_cosine':cosine(*fields)})
    good = [r for r in rows if r['same_green_first_id']]
    anchors = ANCHORS | {'recall_B39_units':candidates}
    save(OUT/'fixed-anchors.json',anchors)
    sources = {str(p):npz_headers(p) for p in (COPY/'discovery-B39.npz',SHAPE/'name-field-000.npz',WORD/'holdout-fields.npz',ALL_LAYER)}
    save(OUT/'case_results.json',{'opened_recall_copy_pairs':rows,'array_inventory':sources})
    old = read(COPY/'conclusion.json')
    save(OUT/'conclusion.json',{'discovery_copy_cases':len(opened),'old_copy_exact_count':old['exact'],
         'old_copy_stopped_at':old['stopped_at'],'old_shape':dict(shape_counts),'candidate_pair_rows':len(rows),
         'same_green_first_id_rows':len(good),'same_green_families':len({r['noun'] for r in good}),
         'same_green_full_sequence_rows':sum(r['same_complete_token_sequence'] for r in good),
         'strict_green_pairs':sum(r['same_green_strict'] for r in rows),
         'same_length_green_pairs':sum(r['same_user_token_length'] for r in good),
         'green_pairs_with_usable_shape_by_name':sum(any(s['control_ok'] for s in r['shape_by_name']) for r in good),
         'green_family_activation_cosine_median':float(np.median([r['historical_green_group_activation_cosine'] for r in good])),
         'strict_same_prompt_triplets':0,'matched_all_layer_gradient_sources':0,'candidate_community_frozen':False,
         'no_new_model_forwards':True,'new_gpu_seconds':0,'required_next':'approval for minimum calibration and discovery acquisition'})
    print('Completed discovery-only archive join and NPY coverage check.',flush=True)


def archive_results(center,archive):
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             Path(__file__).name:'script','runtime.log':'log','preflight.json':'reproducibility','registration.json':'reproducibility',
             'centre-search.json':'reproducibility','fixed-anchors.json':'reproducibility','补采方案与预算-待审批.md':'reproducibility'}
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name,role in files.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(RUN,manifest,'completed','完成同词、形状与全层归因缺件预查。补采待审批。')
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],len(receipt['artifacts']),flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('audit','archive'))
    stage = parser.parse_args().stage
    checked_dir(OUT,128*2**20,operation='同词绿的三臂原场预查')
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if stage=='archive':
        archive_results(center,archive)
        return
    if not (OUT/'registration.json').exists():
        preflight(archive)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('CPU check complete. No model was started. Mixed old source filtered to discovery case rows.\n',encoding='utf-8')


if __name__=='__main__':
    main()
