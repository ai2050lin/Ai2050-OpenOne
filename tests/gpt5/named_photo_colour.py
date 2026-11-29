"""Link reused independent free names to image-disjoint observations of object colour."""
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode

from normed_object_names import BASE, ROOT, Client, checked_dir, read, save, lines, write_lines, file_sha, digest, validate_plan
from within_class_colour import SOURCE, WN_SHA

OUT = BASE/'named_photo_colour_v1'
NAMES = BASE/'normed_object_names_v1'
VAW = BASE/'vaw_colour_polarity_v1'
TITLE = '人类双名物品的实拍颜色与近类先验，排除共用照片后的复核'
METHOD = 'things-double-names-image-disjoint-vg-colour.v2'
WHY = '沿用独立人类命名及其身份，第一次在此面板排除所有 VAW 评估图片后，比较具体物名和近类先验对另一批照片颜色的预测。'
EXCLUDE = {
    'catapult':'投射装置的特定构造与大类不同','chalkboard':'blackboard 直接包含色名',
    'doormat':'welcome mat 是带用途限定的子类','kebab':'两种拼写',
    'pulpit':'讲坛、讲台和站台的所指范围不等','road_sign':'道路标志与街牌范围不同',
    'roof_rack':'行李架未必是车顶行李架','water_fountain':'饮水装置与装饰喷泉可混用',
    'aquarium':'缸体、内容物和完整展示空间可混用','candlestick':'candle holder 包括多种不同形制',
    'eyedropper':'dropper 也可指其他用途的滴管','cooler':'便携冰箱和其他冷却装置均可这样命名',
    'navel':'解剖标志缺少可独立判色的物体表面','handbrake':'手动操纵与停车用途不总等价'}
RULES = dict(identity='Use all 28 exposed THINGSplus cases with an attested lexical alternative. Freeze conservative semantic exclusions and keep their diagnostics. VG must match exact unique sense AND an exact primary/alternate surface name of the whole object. VAW matches on exact names only and gives an upper bound on identity. No inference to particular part or material. Missing single-parent only affects parent comparisons.',
    photo='Remove from VG every image ID in either VAW val or test before splitting. In remaining VG use the original BLAKE2s 80/20 image split. Average the color vector per instance (one vote distributed among colors), then average within image, then across images. Require >=8 images each side, same unique mode, share >=.65 and lead >=.20 on both for a stable photo reference. Separately record VAW label colour by exact name and held panel; IDs from different annotation schemes do not establish a matched region. Report exact numeric same-image/instance keys and retain uncovered cases. No source publication or independent typical-colour claim from reused camera frames.',
    prediction='For each eligible named identity with >=8 train and held images, predict held image colour fractions using train modal colour of that identity vs train modal colour of all other exact-sense children of its unique immediate parent. Require at least 8 parent train images, omit all focal held image IDs from both train estimates by identical split; competitors without an unambiguous ordinary direct parent excluded. One image has equal weight even if multiple objects. Score fractional hit and difference against same held reference, report ties and missing sources. For an identity-specific gain claim require >=24 independent parents AND average difference >=.05 and a 99% family-bootstrap lower bound >0. Images already published, this is not a newly sealed validation.',
    readiness='Count >=24 disjoint independently documented same-parent pairs with distinctly stable colours, two verified names per endpoint, external typical-colour support and compatible references; retain prior scientific gate and no model or interventions here. Report bounds for stable photos alone; count human survey separate from instance colour. A name match to an old Qwen item is for navigation only.')

def history(token):
    checked_dir(OUT, 200*2**20, operation='双名实物照片颜色的档案核对')
    c = Client(token_file=token)
    hits = []
    for field,term in [('method',METHOD),*(('q',t) for t in ('THINGSplus','人类对同一实物','照片物类','VAW','肯定和否定','近类先验','CSLB','McRae','同物双真名'))]:
        j = c.request('/runs?'+urlencode({field:term,'limit':60}))
        hits.append(dict(query=term,total=j['total'],items=[(r['id'],r['plan']['title']) for r in j['items']]))
    assert hits[0]['total'] == 0
    checked = {}
    for key,folder,files in [('names',NAMES,['case_results.jsonl','protocol.json','sensitivity.json','已有实测原题.html','view-check.json']),
            ('photo',SOURCE,['photo-instances.tsv.gz','external-inventory.json']),('vaw',VAW,['source.json','conclusion.json','LICENSE.md']),
            ('old_names',BASE/'dual_name_identity_colour_v1',['protocol.json','conclusion.json'])]:
        ack = read(folder/'server-receipt.json')
        rid = read(folder/'closeout.json')['run'] if (folder/'closeout.json').exists() else read(folder/'conclusion.json')['run']
        live = c.request('/runs/'+rid+'/receipt?verify=true')
        assert live['readback_verified'] and live['receipt_sha256']==ack['receipt_sha256'] and not live['missing_core_roles']
        manifest={a['name']:a['sha256'] for a in live['artifacts']}
        assert all(file_sha(folder/f)==manifest[f] for f in files)
        checked[key]=dict(run=rid,receipt=ack['receipt_sha256'],files={f:manifest[f] for f in files},folder=folder.relative_to(ROOT).as_posix())
    save(OUT/'history.json',dict(matches=hits,sources=checked,increment=WHY,scope='Centre run metadata and four available verified parent receipts; prior private search in the names receipt budget-limited. No sealed prompts read.'))
    print('Verified four parent receipts',flush=True)

def register(token):
    h=read(OUT/'history.json')
    old=read(NAMES/'protocol.json')
    src=read(VAW/'source.json')
    for n in ('val','test'):
        assert file_sha(VAW/(n+'.json'))==src['data/'+n+'.json']['sha256']
    assert file_sha(BASE/'within_class_color_v1/wordnet.zip')==WN_SHA
    qs=[dict(case_id=r['case_id'],name=r['name'],alternate=[a['name'] for a in r['aliases']],sense=r['synset'],
        review=EXCLUDE.get(r['case_id'])) for r in lines(NAMES/'case_results.jsonl') if r['aliases']]
    assert len(qs)==28 and set(EXCLUDE)<=set(r['case_id'] for r in qs)
    write_lines(OUT/'questions.jsonl',qs)
    qsha=file_sha(OUT/'questions.jsonl');entry=file_sha(Path(__file__))
    scor=file_sha(Path(__file__).with_name('named_photo_score.py'))
    from real_object_color_material import OUT as photos
    source_zip=file_sha(photos/'attributes.json.zip')
    assert source_zip==read(SOURCE/'external-inventory.json')['files']['attributes.json.zip']
    literal=read(OUT/'literal-sense/server-receipt.json')
    c=Client(token_file=token)
    r=c.request('/runs?'+urlencode(dict(method=METHOD,limit=60)))
    assert r['total']==0
    save(OUT/'revision-history.json',dict(prior_run=literal['run_id'],prior_receipt=literal['receipt_sha256'],exact_method_hits=r['total'],
        exposure='Literal-name results opened. New normalization and bounding-box endpoints frozen before recomputation, using the same exposed records.'))
    sel=dict(rules=RULES,cautions=EXCLUDE,source_hashes=h['sources'],vaw=src,wn=WN_SHA,code=scor,
        amendment='Normalize every WordNet sense name to its 3.0 byte offset, treating multiple labels for the same offset as one sense; discard missing or genuinely multiple senses. Keep original labels and lexical filters. In shared images use original VG and VAW xywh, same accepted two-name surface and sense candidate, IoU >= .90 with exactly one candidate region at both ends. Report ambiguity, conflicts and colour agreement. Shared regions never count as independent photographs. Keep original thresholds and all 28 names.',
        boxes=source_zip,box_code=file_sha(Path(__file__).with_name('named_photo_regions.py')),literal_receipt=literal['receipt_sha256'])
    plan=old|dict(title=TITLE,objective=WHY,principle=RULES['photo'],criteria=RULES['readiness'],
        hypothesis='独立来源实拍色能补齐双名物品参照，且物品身份优于同类先验。',alternatives=RULES['identity'],
        entrypoint_sha256=entry,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,revision=qsha,
        case_count=len(qs),content_sha256=qsha,questions_file_sha256=qsha,split_manifest_sha256=digest(RULES),exposure='Published records only.'),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([entry,scor]),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert all('same_analysis_key' not in a['reasons'] for a in pf['matches'])
    reg=c.start(pf,'named-photo-colour-'+digest(plan)[:18],'analysis_only',WHY,h['sources']['names']['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from named_photo_score import analyse
        analyse()
