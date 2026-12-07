"""Recheck proposed referents and validate private name-only pilot returns in place."""

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from audit_frozen_colour_answer_transfer import verified
from audit_named_colour_senses import lexicon
from audit_same_colour_holdout_readiness import GATES, MODEL, exposure_graph, name_key, tokenize
from colour_lab_missing_acquisition_audit import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, readback, save, validate_plan
from prepare_named_colour_panel import OUT as PARENT
from run_colour_lab_site_capture import assert_closed
from unaided_colour_memory import CUES


OUT = PARENT.parent / 'same-colour-human-intake-review'
PILOT_INBOX = PARENT.parent / 'private-human-pilot-inbox'
RUN = 'unaided-same-colour-human-intake-review-v1'
METHOD = 'unaided-same-colour-human-intake-review.v1'

# Colour of an identified organism, evidence of polysemy, and survey votes are distinct.
SOURCES = {
    'american_robin':'https://nationalzoo.si.edu/animals/american-robin',
    'mallard':'https://www.allaboutbirds.org/guide/Mallard/id/',
    'peacock_bird':'https://nationalzoo.si.edu/animals/common-peafowl',
    'peacock_butterfly':'https://butterfly-conservation.org/news-and-blog/species-of-the-month-peacock',
    'orca':'https://www.fisheries.noaa.gov/species/killer-whale',
    'buffalo':'https://www.nps.gov/subjects/bison/about.htm',
    'goldfinch':'https://www.allaboutbirds.org/guide/american_goldfinch/id',
}
NOTES = {
    'robin':('rebind_or_hold','WordNet primary refers to an Old World robin. American robin belongs to a different species and the salient tone describes the breast.',('american_robin',)),
    'buffalo':('rebind_or_hold','Buffalo is used for American bison and for African or Asian buffalo. A regional name alone does not establish the physical referent.',('buffalo',)),
    'elk':('rebind_or_hold','The primary WordNet definition is moose in North America. Recheck the American wapiti sense and families before using the bare name.',()),
    'mallard':('scope_or_history','The duck family must be checked against prior duck. The green head describes the male and mixed plumage is typical overall.',('mallard',)),
    'peacock':('rebind_or_hold','The primary WordNet listing describes a butterfly. The male bird has a multi-coloured train and is a different referent.',('peacock_bird','peacock_butterfly')),
    'goldfinch':('literal_colour_cue','The name itself contains gold. Its primary gloss also describes male summer plumage, and the bird changes appearance seasonally.',('goldfinch',)),
    'orca':('whole_object_multicolour','NOAA describes black upper surfaces, white underside and eye patches. An open single-colour consensus would require human evidence for the unqualified name.',('orca',)),
    'stoat':('scope_or_history','The primary gloss describes the brown summer form of ermine. Bare name leaves season open.',()),
    'lark':('rebind_or_hold','Primary gloss describes yellow-breasted North American songbirds, while other senses include different larks. Do not inherit yellow as whole-object ground truth.',()),
    'chick':('scope_or_history','The target is a live young bird, but age alone does not imply domestic chicken across all readings. The old palette result remains a separate source.',()),
    'locust':('scope_or_history','Species, phase and age can alter appearance. Existing Japanese colour report does not bind the current whole-object English question.',()),
    'hoop':('rebind_or_hold','Primary gloss is a skirt support, not necessarily a play hoop or basketball rim.',()),
    'staple':('rebind_or_hold','Primary gloss is a commodity, but the physical fastener is a different sense.',()),
    'mortar':('rebind_or_hold','The primary gloss is one concrete sense, while building mortar and the grinding vessel are separate senses.',()),
    'pike':('rebind_or_hold','Primary gloss is a road. Fish and other object senses change the experiment category or family.',()),
    'spade':('rebind_or_hold','Primary gloss is a playing card. The digging implement is a distinct physical referent.',()),
    'carp':('rebind_or_hold','Primary gloss is cooked fish flesh. Live fish and served food specify different attributes.',()),
    'grouse':('rebind_or_hold','Primary gloss is cooked bird flesh. Rebind live bird or verify that food is actually intended.',()),
    'haddock':('rebind_or_hold','Primary gloss is flesh. Whole fish, raw flesh and cooked or preserved food have different surface scopes.',()),
    'herring':('rebind_or_hold','Primary gloss is processed fish flesh. The living animal is a distinct colour question.',()),
    'cod':('rebind_or_hold','Primary gloss is a seed vessel. Both live fish and food senses must be checked against history if selected.',()),
    'tuna':('rebind_or_hold','Primary gloss is a prickly pear. Fish and canned food readings need fresh sense binding.',()),
    'foil':('scope_or_history','The old list already contains aluminium foil. Check the broader bare name and the same material family explicitly.',()),
    'sling':('rebind_or_hold','Primary gloss is a mixed drink, distinct from support and carrying devices.',()),
    'chamois':('rebind_or_hold','Primary gloss is leather. The live animal and synthetic or treated materials are different scopes.',()),
}

EXTRA_NOUNS = '''agouti,albatross,alligator,anole,anteater,antelope,axolotl,barbet,barracuda,beetle,beluga,
bittern,bluegill,booby,bonito,brambling,capuchin,capybara,centipede,cockatoo,cockle,cormorant,coyote,crane,
cuttlefish,damselfly,dingo,drongo,dugong,earthworm,eclectus,ermine,flounder,fulmar,gannet,gar,gerbil,gibbon,
gnat,grackle,griffon,grouper,guenon,hagfish,hamster,hare,heron,hyena,jackal,jaguar,kestrel,kingfisher,
krait,lemming,leopard,limpet,loon,loris,macaque,macaw,marmot,millipede,minnow,mongoose,moorhen,mosquito,moth,
mudskipper,mussel,narwhal,nautilus,nuthatch,ocicat,opossum,oribi,ostrich,otter,oyster,pangolin,penguin,
perch,peregrine,pheasant,phalarope,pika,prawn,ptarmigan,quokka,raccoon,rattlesnake,razorbill,retriever,
ringtail,salamander,sandgrouse,savanna monitor,scallop,sculpin,shad,shrew,siskin,skua,sloth,sole,sprat,
tanager,tapir,tarsier,teal,termite,tern,thrush,toad,tortoise,trout,turkey,weasel,whimbrel,wildebeest,
wolverine,wombat,woodcock,woodpecker,wren,yak,zander,
abacus,accordion,anvil,apron,armoire,awl,balaclava,bannister,barometer,bathtub,bayonet,beaker,bellows,
beret,bit,bobbin,bollard,bookend,brace,bracket,brazier,bulldozer,burner,bushel,cabinet,caliper,canteen,
carboy,cardigan,carillon,castanet,cauldron,cello,censer,chandelier,chaplet,charger,chime,chisel,clamp,
clarinet,clasp,clog,colander,cooktop,coronet,corset,crucible,cufflink,cupboard,cutlass,cymbal,dagger,
decanter,desk,detent,diapason,diode,dirigible,doorstop,dovetail,drum,dumbbell,earmuff,easel,ejector,eraser,
escutcheon,ferrule,fiddle,file,firebox,flywheel,footstool,funnel,fuse,gaiter,gasket,gearbox,goblet,gong,
gramophone,grater,griddle,grille,grommet,guitar,hacksaw,halter,handrail,harmonica,hatchet,headlamp,helmet,
hitch,hood,hotplate,hubcap,hydrant,jig,jug,kayak,kazoo,keycap,kiln,kite,knocker,ladle,latch,lavalier,
lawnmower,legging,letterbox,lintel,locket,mandolin,manometer,marimba,mask,mat,microphone,millstone,mitre,
moccasin,monocle,mouthpiece,muffler,nozzle,oboe,ottoman,padlock,panpipe,parasol,parka,pedestal,penknife,
periscope,phonograph,piano,pickaxe,pier,pinwheel,plank,plunger,porringer,postbox,prism,pulley,punch,quiver,
radiator,rake,rasp,ratchet,reamer,reel,relay,rivet,roller,rosin,rudder,sander,satchel,scabbard,scarf,
scraper,scythe,shackle,shaker,shingle,shutter,sieve,silo,siphon,sledge,sluice,smock,snare,sofa,solder,
soundboard,speedometer,spigot,spindle,spoon,spring,stethoscope,stile,stiletto,stirrup,stopcock,strainer,
strut,swab,switch,tap,teapot,thimble,tieplate,tincture,tipper,toaster,tongs,transistor,trellis,trowel,
trumpet,tuba,turnbuckle,tweezers,typewriter,ukulele,vacuum flask,ventilator,vernier,vial,viola,violin,
vise,washbasin,waterwheel,wedge,whisk,winch,windlass,workbench,yoke,zipper'''


def log(message):
    line = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds') + ' ' + message
    print(line,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(line,file=stream,flush=True)


def preregister(archive):
    names = ('protocol.json','questions.jsonl','pilot-design.json','authorization.json','case_results.json','conclusion.json')
    source = verified(archive,PARENT,names)
    results = []
    for field,term in (('method',METHOD),('q','试填'),('q','验票'),('q','旧物义'),('q','问卷回收')):
        matches = []
        offset = 0
        while True:
            page = archive.request('/runs?' + urlencode({field:term,'offset':offset,'limit':200}))
            matches.extend(r['id'] for r in page['items'])
            offset += len(page['items'])
            if not page['items'] or offset >= page['total']:
                break
        if len(set(matches)) != page['total']:
            raise ValueError('Incomplete duplicate query')
        results.append({'field':field,'term':term,'matches':matches})
    if results[0]['matches']:
        raise ValueError('Exact intake review already registered')
    save(OUT/'centre-search.json',{'parent':source,'queries':results})
    plan = read(PARENT/'protocol.json')
    if file_sha(MODEL/'tokenizer.json') != plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer changed')
    criteria = {'parent':source,'sources':SOURCES,'review_notes':NOTES,'gates':GATES,
                'new_prospect_names_sha256':digest(EXTRA_NOUNS),'maximum_extra_lexical_prospects':60,
                'exclude_test_fixtures_from_research_ballots':True,'pilot_counts_never_formal':True,
                'two_independent_human_reviewer_records_required_by_approved_plan':True}
    plan.update(title='无档案颜色 · 候选物义追查与私有试填验票',
                objective='区分可自动排除的物义错配、待独立复核对象和真实回收的试填。',
                principle='复用父档裸物名和开放历史。保存词义、颜色部位和家族反例。只汇总试填回执技术状态。',
                hypothesis='一部分初筛优选会因词典义与实际理解不同而无法直接进入正式问卷。',
                alternatives='地域、性别、季节、部位或产品型号改变物义或表色。',
                criteria='逐项产出复核提示并完成本地验票。保留原材料门，真实数据为空时不冻结或启动模型。')
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),
                             selection=criteria,scoring_sha256=digest(criteria))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check = archive.preflight(plan)
    if not any(row['run_id']==source['run_id'] and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('No parent acquisition match')
    save(OUT/'preflight.json',check)
    registration = archive.start(check,RUN,'analysis_only','自动复核已开放词义、历史近邻及离线试填字段。',source['run_id'])
    if registration['plan_sha'] != digest(plan):
        raise ValueError('Invalid registration')
    save(OUT/'registration.json',registration)


def validate_return(ballot, design):
    expected_fields = {'schema','pilot_id','practice_code','consent','answers'}
    if not isinstance(ballot,dict) or set(ballot) != expected_fields:
        return 'unknown_fields_or_non_object',None
    if ballot['schema'] != design['schema'] or ballot['pilot_id'] != design['id']:
        return 'wrong_pilot',None
    code = ballot['practice_code']
    if not isinstance(code,str) or code not in design['by_code']:
        return 'unassigned_code',None
    if ballot['consent'] is not True:
        return 'consent_missing',code
    answers = ballot['answers']
    names = design['by_code'][code]
    if not isinstance(answers,list) or len(answers) != len(names):
        return 'incorrect_item_count',code
    for answer,name in zip(answers,names):
        if not isinstance(answer,dict) or set(answer) != {'name','response'} or answer['name'] != name:
            return 'wrong_item_or_order',code
        response = answer['response']
        if not isinstance(response,str) or not response.strip() or len(response.encode('utf-16-le','surrogatepass'))>240:
            return 'blank_or_overlong',code
    return 'schema_valid',code


def intake(inbox,design):
    status = Counter()
    codes = Counter()
    valid = set()
    for path in sorted(inbox.glob('colour-practice-P*.json')):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(inbox) or path.stat().st_size>24_576:
            status['unsafe_or_oversize_file'] += 1
            continue
        try:
            ballot = read(path)
        except (ValueError, OSError):
            status['unreadable_or_invalid_json'] += 1
            continue
        reason,code = validate_return(ballot,design)
        if code:
            codes[code] += 1
        status[reason] += 1
        if reason=='schema_valid':
            valid.add(code)
    duplicates = {code for code,count in codes.items() if count>1}
    return {'schema_check_counts':dict(status),'files_seen':sum(status.values()),
            'duplicate_codes':len(duplicates),'unique_schema_valid':len(valid-duplicates),
            'human_origin_verified_by_script':False,'formal_votes_added':0}


def review():
    parent = read(PARENT/'case_results.json')
    short = set(parent['shortlist'])
    _,_,_,old,old_senses,_,_ = exposure_graph()
    if not set(NOTES) <= short:
        raise ValueError('Shortlist changed')
    rows = []
    for row in parent['candidate_prescreen']:
        name = row['name']
        if name not in short:
            continue
        status,note,links = NOTES.get(name,('needs_independent_review','Physical scope, alternative meanings and earlier relatives require final review.',()))
        other_overlap = sorted(r['id'] for r in row['other_senses'] if r['id'] in old_senses)
        rows.append({'name':name,'category':row['category'],'layout':row['two_frame_layout'],
                     'original_sense':row['sense'],'gloss':row['gloss'],'other_senses':row['other_senses'],
                     'alternate_senses_seen_in_open_history':other_overlap,'status':status,'finding':note,
                     'sources':[SOURCES[key] for key in links],
                     'explicit_history_neighbours':([n for n in ('duck','duckling') if n in old] if name=='mallard' else []),
                     'independent_signoffs':0,'accepted_human_hue':None})
    assert len(rows)==len(short)
    return rows


def additional_prospects():
    from transformers import AutoTokenizer

    old_bank = read(PARENT/'case_results.json')['candidate_prescreen']
    previous = {r['name'] for r in old_bank}
    selected = set(read(PARENT/'case_results.json')['shortlist'])
    used = {k for r in old_bank if r['name'] in selected for k in r['family_keys']}
    index,senses = lexicon()
    _, _, attrs, names_seen, senses_seen, parents_seen, tails_seen = exposure_graph()
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    prospects = []
    for name in sorted({name_key(s) for s in EXTRA_NOUNS.replace('\n','').split(',')} - previous - {''}):
        offsets = index.get(name.replace(' ','_'),())
        if len(offsets)!=1:
            continue
        sid = offsets[0]
        category, parents = attrs.get(sid,(None,()))
        if category not in ('05','06') or not parents or sid in senses_seen or set(parents)&parents_seen:
            continue
        aliases = senses[sid]['synonyms']
        if name in names_seen or set(aliases)&names_seen or name.split()[-1] in tails_seen:
            continue
        if any(cue in name for cue in CUES if len(cue)>=4):
            continue
        layout = tokenize(tokenizer,name)
        if not layout or layout[0][0]!=layout[1][0] or layout[0][0] not in (1,2,3):
            continue
        family = {f'lemma:{lemma}' for lemma in aliases} | {f'parent:{p}' for p in parents} | {f'sense:{sid}'}
        rank = {('05',1):0,('05',2):1,('06',1):2,('06',2):3}
        prospects.append((rank.get((category,layout[0][0]),4),name,category,layout,sid,family))
    kept = []
    for _,name,category,layout,sid,family in sorted(prospects):
        if family & used:
            continue
        used |= family
        kept.append({'name':name,'category':category,'layout':layout,'sense':sid,
                     'gloss':senses[sid]['gloss'],'family_keys':sorted(family),'status':'prospect_pending_independent_review'})
        if len(kept)==60:
            break
    return kept


def run_check():
    log('Checking all prior shortlist rows and reading only the approved private pilot inbox.')
    rows = review()
    design = read(PARENT/'pilot-design.json')
    files = intake(PILOT_INBOX.resolve(),design)
    counts = dict(Counter(r['status'] for r in rows))
    log('Screening supplemental animal and artifact names against the same frozen tokenizer and open family inventory.')
    extras = additional_prospects()
    save(OUT/'case_results.json',{'review':rows,'pilot_intake':files,'additional_lexical_prospects':extras})
    save(OUT/'conclusion.json',{'shortlist_reviewed':len(rows),'note_categories':counts,
         'explicit_rebind_or_colour_cue':counts['rebind_or_hold']+counts['literal_colour_cue'],
         'max_unchanged_roster_even_if_every_other_name_passed':len(rows)-counts['rebind_or_hold']-counts['literal_colour_cue'],
         'alternate_sense_overlap_rows':sum(bool(r['alternate_senses_seen_in_open_history']) for r in rows),
         'additional_lexical_prospects':len(extras),
         'additional_priority_buckets':dict(Counter(f'{r["category"]}/{r["layout"][0][0]}' for r in extras)),
         'inbox':PILOT_INBOX.name,'actual_schema_valid_pilot_returns':files['unique_schema_valid'],
         'independent_review_signoffs':0,'new_admitted_families':0,'new_admitted_shape_pairs':0,
         'formal_roster_frozen':False,'gpu_seconds':0,'model_forwards':0})
    log(f'Checked {len(rows)} candidate rows and {files["files_seen"]} returned files.')


def finish(center,archive):
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script'}
    extras = ('centre-search.json','preflight.json','registration.json','validator-qa.json','操作说明.md')
    roles.update(dict.fromkeys(extras,'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name,role in roles.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.exists() else archive.submit(
        RUN,manifest,'completed','词义和私有试填验票准备完成。保留真实采集的缺口。')
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],len(receipt['artifacts']),flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('review','intake','archive'))
    parser.add_argument('--inbox',type=Path)
    args = parser.parse_args()
    if args.stage=='intake':
        if args.inbox is None or not args.inbox.is_dir():
            parser.error('intake requires a real private return directory via --inbox')
        print(json.dumps(intake(args.inbox.resolve(),read(PARENT/'pilot-design.json')),indent=2))
        return
    checked_dir(OUT,96*2**20,operation='裸物名物义和私有答卷复核')
    checked_dir(PILOT_INBOX,32*2**20,operation='开放旧题试填的本地私有收件入口')
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if args.stage=='archive':
        finish(center,archive)
        return
    if not (OUT/'registration.json').exists():
        preregister(archive)
    if not (OUT/'conclusion.json').exists():
        run_check()


if __name__=='__main__':
    main()
