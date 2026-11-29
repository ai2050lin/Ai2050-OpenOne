"""Register the finite dry-bean cultivar list and frozen specimen/alias eligibility rules."""
from urllib.parse import urlencode
from pathlib import Path
from datetime import datetime,timezone
from shutil import copyfile
import sys
from club_shirt_catalogue import OUT as PREVIOUS, read,save,rows,Client,file_sha,digest,validate_plan,checked_dir
from club_shirt_catalogue_access import NEXT as METHOD

OUT=PREVIOUS.parent/'bean_seedcoat_material_v1'
TITLE='具名普通菜豆的干籽种皮能否区分品种身份与大类常见色'
WHY='冻结北美干豆品种名录，首次按同一物种、同一成熟籽粒部位核对单色种皮、两个自然真名及独立观察来源；区分身份、市场类别先验和品系代码。'
ENTRY=Path(__file__).resolve()
ROSTER='https://cucurbitbreeding.wordpress.ncsu.edu/2016/05/23/beans-dry/'
RULE=dict(frame='All distinct cultivar entries in the named North American Beans, Dry list dated 23 May 2016, including currently exposed AC Compass and AC Alberta Pink; resolve repeats across volumes (canonical cultivar, breeder/registry). Include only verified Phaseolus vulgaris. Report page coverage and parse omissions; absence in one list never equivalent to nonexistence.',
          identity='Each endpoint has two actually documented natural names of the same cultivar, neutral to colour. Breeder selections, PI/accession/PVP numbers, seed SKU, species/generic class, literal colour word, ad hoc shortening, translated duplicates and near-identical spelling do not count as independent natural names; preserve their evidence roles. Freeze normalization and query with aliases only. No invented aliases. Keep 2x12 disjoint comparable identity pairs as the material floor; similar category cannot silently substitute for exact matched market class when testing market prior.',
          colour='Whole mature, newly dried, unprocessed seed coat of same cultivar. Exclude pod, flesh, hilum, immature, cooked, aged/darkened and treated seed. Patterned coats retain primary/secondary, do not admit as single stable hue. Separate exact basic hue from tan/buff/cream and uncertain mixtures; do not force a mapping. Distinguish documented dry-bean market class from species. Report within-species counts and within independently documented same market class separately; enforce within claimed comparison class when assessing the causal identity claim.',
          sources='Use published descriptor/cultivar records with provenance; NCSU roster and reprints of the breeder application count once. Confirmation needs independently originated observations of the same cultivar and named plant part, preferably germplasm descriptors with accession, harvest/observation batch plus independently sampled voucher or trials. GRIN mirrors, application and retyped abstracts do not add origins. PI 661700 and PVP form URLs are exposed source-format examples, not admitted cases.',
          scope='CPU material audit only. Check source policy first. Enumerate complete frame once, then calculate upper bounds in order of low-cost constraints; stop expensive lookups if an earlier provable bound fails, record unknowns accurately. For potentially viable rows, preserve source, copy-independent identity, phenotype and readback. No testing closed flower-name panels or GPU in this run.',
          decide='Keep previous 24 disjoint near-class, different-hue pairs on independently substantiated identities with true aliases and two qualified sources; record family independence by shared breeding lines, shared naming histories and source replicates, reserve 12+12 separately. Report genus, seed category and market class baselines and whether there is independent residual variation. Distinguish unmet evidence from zero specimens. If the goal is not identifiable, close the tested scope before new material. A successful material gate requires separate family-based frozen local Qwen3-14B free-generation protocol.')
def register(token):
    checked_dir(OUT,48*2**20,operation=TITLE)
    if (OUT/'registration.json').exists():
        print(read(OUT/'registration.json')['id']);return
    c=Client(token_file=token); old_run=read(PREVIOUS/'closeout.json')
    receipt=c.request('/runs/'+old_run['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==old_run['receipt']
    recent=read(PREVIOUS/'next-family-lookup.json')
    methods=c.request('/runs?'+urlencode(dict(method=METHOD,limit=100)))
    assert methods['total']==0
    history=recent|dict(parent=old_run['run'],parent_receipt=old_run['receipt'],exact_now=methods['total'],utc=datetime.now(timezone.utc).isoformat())
    save(OUT/'history.json',history)
    frame=dict(rule=RULE,roster=ROSTER,prior_receipt=old_run['receipt'],scope_status='roster entries enumerated only after registration')
    save(OUT/'frame.json',frame)
    rows(OUT/'questions.jsonl',[dict(case_id='roster/beans-dry-20160523',question='How many non-overlapping, comparable bean cultivar pairs have independently confirmed, different single mature seed-coat colours and neutral natural names?',frame=ROSTER)])
    old=read(PREVIOUS/'protocol.json');code=file_sha(ENTRY);q=file_sha(OUT/'questions.jsonl')
    plan=old|dict(title=TITLE,objective=WHY,principle=RULE['colour'],hypothesis='在同类种皮内，真实品种身份可能在类别常见色之外提供可检验的颜色差异。',alternatives='品系代码不识别、市场类型已决定颜色、名称泄露、混色或亲缘与材料来源重复。',criteria=RULE['decide'],entrypoint_sha256=code,
        dataset=old['dataset']|dict(id=METHOD,content_sha256=q,split_manifest_sha256=file_sha(OUT/'frame.json'),exposure='published list; named examples disclosed; material discovery only'),
        acquisition=old['acquisition']|dict(model_id='External cultivar registry and seed phenotypes (CPU)',model_snapshot=digest(frame),inputs_sha256=q,code_sha256=code,seed=3245),
        analysis=old['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=RULE))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'bean-seedcoat-'+digest(plan)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',reg);copyfile(ENTRY,OUT/'test.py');print(reg['id'])

if __name__=='__main__':
    register(sys.argv[1])
