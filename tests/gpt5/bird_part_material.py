"""Register and audit paired visible colours from the CUB-200-2011 annotation release."""
from pathlib import Path
from urllib.parse import urlencode
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flag_corner_material import Client,checked_dir,save,read,digest,file_sha,runtime_identity,validate_plan,write_lines

OUT=ROOT/'tests/gpt5/result/bird_part_material_v1'
ENTRY=Path(__file__).resolve()
METHOD='bird-body-part-colour-material.v1'
DATA='https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz'
TAXON='https://www.pwrc.usgs.gov/BBL/Bander_Portal/login/speclist.php'
MD5='97eceeb196236b17998738112f37df78'
PARTS=('back','belly','breast','crown','forehead','nape','throat')
RULE=dict(
    source='CUB-200-2011 DOI 10.22002/D1.20098, official release with pinned whole-archive MD5. Only retain annotation text and IDs. Use exact USGS BBL common-name to single species binomial joins, after casefold, stripping punctuation and spaces; ambiguous or unmatched identities, overt colour adjectives including buff, chestnut, rufous, golden, indigo, painted, etc., and names previously prompted in the real-object photo/CoDa corpus excluded from strict future tests. Record possible synonym and pretraining exposure. No clinical, sensory or optical claims.',
    question='公开照片中，哪些鸟种的两个可见部位颜色不同，而在同一个部位上又能分辨不同鸟种？',
    unit='Each original image ID (not guaranteed independent wild individual), species, and each of back, belly, breast, crown, forehead, nape, throat. Keep original positive and negative votes, confidence and part visibility. Aggregate only visible and probably/definitely positive (codes >=3); allow multiple positive colours. Strict training and validation require an unambiguous set of mapped positive votes on the image; all original uncommon colours and unmappable mixtures retained separately. Basic hues as original; grey maps to gray. Buff, rufous and iridescent remain unmatched for strict scoring. No colour assigned from absent or negative observations. No verified age/sex tags presumed.',
    grouping='Photographer, specimen, age, moult, sex and light can confound colour. Do not assume fields unavailable in the release are observed. Official train images alone define each species/part modal hue: >=10 usable photo IDs, modal frequency >=.65, lead over runner-up >=.25. Ties fail. Within one species, require different modal hues and >=8 training photos with both parts eligible, >=60% visibly support the two predicted hues on the same image. Confirm frozen claims on official test images (>=8 joint photos, >=60% correct same-image pair); never substitute different parts after this check. Report source image IDs and opposite examples. Single-image multi-basic hue votes split unit mass; strict joint criterion uses a unique hue per part. Complementary marginal estimates retain all eligible votes.',
    capacity='Select one training-only within-species part pair per genus, highest joint support fraction then size, fixed hash ties. Separate 2-species x 2-part panel: each species has two different colours and both corresponding parts differ across species, both part pairs satisfy within-species requirements; prefer exact reversals. Max-cardinality genus-disjoint matching on training rows. Freeze match identities before official test is scored. Report independent genera and paired groups, failure reasons and strict capacities for each task separately. Separate discovery and held wordings and distinct genus sets for any later model test. Per half aim 24 independent groups; >=18 of 24 directional wins has one-sided alpha .025 and >.80 power if true directional success .80. For an exact 24+24 model challenge require 48 externally confirmed groups and >=80% of the frozen material qualifies externally. Sample 24/24 if available. Forward work separately freezes compound behavior and actual power; no post-test swap.',
    baselines='Use only training images for global, whole species (across included parts), generic part (other species), or matching species+part baseline. Predict independent images; report matched denominators. No photo in textual prompts. Material run is CPU only; no GPU, no neurons. A source discrepancy, unknown attribute map, absent required observations, insufficient independent groups or technical incompleteness is explicitly recorded.')

def register(token):
    checked_dir(OUT,3*2**30,operation='鸟类同图部位颜色原始资料与容量查重')
    c=Client(token_file=token)
    history=[]
    for k,v in [('method',METHOD),('q','CUB-200'),('q','羽色'),('q','鸟类'),('q','器官'),('q','同类物名')]:
        a=c.request('/runs?'+urlencode({k:v,'limit':12}))
        history.append(dict(query=[k,v],total=a['total'],hits=[dict(id=x['id'],title=x.get('title') or x.get('plan',{}).get('title')) for x in a['items']]))
    save(OUT/'history.json',history)
    if history[0]['total']:raise RuntimeError('Check the existing study before re-registration.')
    parent=ROOT/'tests/gpt5/result/real_object_color_atlas_v1/model-objects.jsonl'
    qfile=OUT/'questions.jsonl'
    write_lines(qfile,[dict(case_id=str(i),parts=PARTS,objective=RULE['question']) for i in range(1,11789)])
    code=file_sha(ENTRY);data=digest([DATA,MD5,11788,file_sha(qfile)]);qsha=file_sha(qfile)
    plan=dict(schema='research_test_plan.v1',kind='real',title='鸟种和身体部位怎样共同约束真实羽色：同图可见性与独立照片检验',objective=RULE['question'],
        hypothesis='不含颜色线索的鸟种中，有足够多独立属能用两个可见部位的不同羽色模式区分物种和部位。',alternatives='鸟名泄漏颜色，拍摄视角、性别、换羽或近缘种造成表观关联。',principle=RULE['grouping'],criteria=RULE['capacity'],
        domains=['KN'],family_ids=['real-object-color','bird-visible-part'],entrypoint_sha256=code,
        dataset=dict(id='CUB200-2011-image-part-colour',revision='CaltechDATA-v1/annotation-only',case_count=11788,content_sha256=qsha,split_manifest_sha256=digest([MD5,'official train_test_split.txt']),exposure='Public external labels, raw observations unopened at preregistration; no model questions.'),
        acquisition=dict(model_id='CUB-200-2011 reference (CPU)',model_snapshot=data,tokenizer_sha256=digest('CUB attribute & part IDs'),inputs_sha256=data,code_sha256=code,environment_sha256=digest(runtime_identity()),precision='original human attribute and confidence codes',seed=3155,generation=dict(model_forward=False),capture=dict(layers=['source annotation'],readouts=list(PARTS),boundary='per identified image by species, visible keypoint, and observer confidence')),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence'],selection=RULE|dict(source=DATA,author_md5=MD5,reference_rules=RULE['source'],taxon=TAXON,previous_names=file_sha(parent))))
    validate_plan(plan);pf=c.preflight(plan);save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
    reg=c.start(pf,'bird-parts-reference-'+digest(plan)[:18],'new_acquisition','既有器官与颜色研究缺逐图可见性和作答者把握度。本次用同图异色、跨鸟种固定部位及严格留出，分开测量部位、身份和类别先验。')
    save(OUT/'registration.json',reg);print('registered',reg['id'],flush=True)

if __name__=='__main__':register(sys.argv[1])
