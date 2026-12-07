"""Review old name referents and plan an unopened human colour reference panel."""

from collections import Counter, defaultdict
from datetime import datetime
from math import comb
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from audit_frozen_colour_answer_transfer import verified
from audit_same_colour_holdout_readiness import APPROVED, GATES, MODEL, OUT as READINESS, WORDNET, exposure_graph, name_key, tokenize
from audit_targeted_human_colour_material import OUT as TARGETED
from colour_lab_missing_acquisition_audit import CENTER, COLORS, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, readback, save, validate_plan
from run_colour_lab_site_capture import assert_closed
from unaided_colour_memory import CUES


PREVIOUS = TARGETED.parent / 'same-colour-named-referent-review'
OUT = TARGETED.parent / 'same-colour-named-referent-review-v2'
RUN = 'unaided-same-colour-named-referent-review-v2'
METHOD = 'unaided-same-colour-named-referent-review.v2'
PRIORITY = (('05', 1), ('05', 2), ('06', 1))

# These are semantic decisions about the cited object, not labels inferred from the model.
REVIEW = {
    'aluminium foil': ('aluminum', 'alternate_reference', 'Metal foil is the intended object. The gray reference is from a palette task.'),
    'bandage': ('protects an injured part', 'translated_reference', 'White refers to the wound dressing. Adhesive and textile types can differ, and the human task used the Japanese name.'),
    'basketball': ('inflated ball', 'referent_correction', 'Orange refers to the ball, not the sport.'),
    'chick': ('young bird', 'alternate_reference', 'Yellow refers to a live juvenile bird. The source forced a colour choice.'),
    'cigar': ('roll of tobacco', 'source_check', 'Brown refers to the outer wrapper. Tanaka and Presnell independently report 97% brown in a name task after feature listing, which differs from the planned first unprompted response.'),
    'cinnamon': ('aromatic bark', 'alternate_reference', 'The source names cinnamon generally, without resolving bark versus powder. Its answer was selected from a palette.'),
    'daffodil': ('showy often yellow flowers', 'scope_unresolved', 'Expected colour refers to the flower, while the unqualified name can denote the whole plant.'),
    'duckling': ('young duck', 'referent_correction', 'The intended stimulus is the living juvenile bird, not the meat. The animal family still has to be checked against ducks.'),
    'excavator': ('machine for excavating', 'referent_correction', 'The yellow exemplar is a machine, not a worker. Correcting category does not establish a vote margin.'),
    'feces': ('solid excretory product', 'alternate_reference', 'The name denotes the substance. The source forced a colour choice.'),
    'iceberg': ('mass of ice', 'alternate_reference', 'The name denotes a floating ice mass. The source forced a colour choice.'),
    'locust': ('migratory grasshoppers', 'translated_reference', 'Green refers to the insect in the Japanese naming study. Species and phase can change appearance.'),
    'penny': ('fractional monetary unit', 'scope_unresolved', 'Reported brown is about a physical coin. The unresolved country, issue/material and condition cannot be supplied after seeing the label.'),
    'rainforest': ('forest with heavy annual rainfall', 'alternate_reference', 'Named forest type, with green chiefly about the canopy. The source forced a colour choice.'),
    'seaweed': ('plant growing in the sea', 'taxonomy_conflict', 'WordNet stores this marine-algae gloss in noun.animal. The experiment cannot match it as an animal.'),
    'shoes': ('footwear shaped to fit', 'referent_correction', 'The source denotes footwear, not a situation. Generic shoe colours vary and its Japanese aggregate is not English open response.'),
    'turnip': ('edible white or yellow root', 'scope_unresolved', 'Root surface, flesh and variety matter. The translated study did not isolate them for this English prompt.'),
    'urine': ('liquid excretory product', 'alternate_reference', 'The name denotes the substance. The source forced a colour choice.'),
}

LEADS = [
    {'name':'Harris colour-name image retrieval', 'url':'https://ueaeprints.uea.ac.uk/id/eprint/53393/1/2015HarrisMDCPhD.pdf',
     'checked':'Section 5.5, pp. 137–139, and Appendix C. Eight named targets, eight participants, descriptions of area fractions across colours.',
     'example':'Six people gave the same four-colour distribution for juggling ball. This is agreement on a multicolour answer, not support for a single usual hue.',
     'targeted_items':['juggling ball','rubber duck','snowman ornament','marmite jar'], 'new_qualified':0},
    {'name':'Bramão and colleagues colour diagnosticity', 'url':'https://pure.mpg.de/pubman/item/item_532423_12/component/file_633559/Bramao_The%20Influence%20of%20Color%20Information_J_Gen_Psych_2011.pdf',
     'checked':'2011 methods and appendices A/B. Rated 1–5 diagnosticity while looking at photos. Low-diagnostic stimulus colours could be assigned by the researchers.',
     'example':'Supports basketball as a concrete object. Appendix colour columns are stimulus labels, not named-item votes.',
     'targeted_items':['basketball','chick','cigar','tire','binoculars'], 'new_qualified':0},
    {'name':'Palmer and Schloss colour associations', 'url':'https://doi.org/10.1073/pnas.0906172107',
     'checked':'Object association starts with a displayed colour, and object–colour similarity uses a visible swatch. Direction and visual context differ.',
     'targeted_items':[], 'new_qualified':0},
    {'name':'Tanaka and Presnell Experiment 1', 'url':'https://link.springer.com/content/pdf/10.3758/BF03207619.pdf',
     'checked':'Participants gave a typical colour after listing features of the same named objects. The appendix gives modal percentages, not the individual first independent colour reports or full distributions.',
     'example':'Basketball orange 77%, cigar brown 97%, and penny brown 93%. These percentages imply the published modal colour exceeds any rival by more than 20 points in that task. The distinct first-mention column scores spontaneous features, not runner-up colours.',
     'targeted_items':['basketball','cigar','penny','baseball','tennis ball','pig','tiger','donkey','bee'], 'new_qualified':0},
    {'name':'Gibson and colleagues object colour naming', 'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC5635863/',
     'checked':'Sixteen items are enumerated in the recollection method, with 29 English participants after the chip naming and colour-term focal tasks. None is a suitable new animal or manufactured item in the priority bins.',
     'targeted_items':[], 'new_qualified':0},
    {'name':'Norlund and colleagues Memory Colors', 'url':'https://aclanthology.org/2021.blackboxnlp-1.10.pdf',
     'checked':'Prior source reuse. Sec. 2.1 and Fig. 4 explicitly provide eleven colour options. Accepted majority at least 8/11 in that task, so the within-task margin is at least 5/11 even without exact runner-up.',
     'targeted_items':['chick','duckling','aluminium foil','seaweed'], 'new_qualified':0},
    {'name':'Nagai and Yokosawa Japanese free naming', 'url':'https://www.l.u-tokyo.ac.jp/AandC/documents/past/3/nagai.pdf',
     'checked':'Prior source reuse. The 54 participants saw Japanese names and freely named the typical colour after an earlier feature-list stage. Appendix A prints modal approval, not the runner tally.',
     'example':'Locust green 98%, bandage white 100%, excavator yellow 65%, shoes black 65%. Source modality and scope are kept with these records.',
     'targeted_items':['locust','bandage','excavator','shoes'], 'new_qualified':0},
]

# Prospective material only. Physical senses, names, familiarity and publication overlap
# are screened separately from the independent human results to be collected after approval.
PROSPECTS = '''auk,barnacle,basilisk,bat,beaver,bison,boar,bobcat,bonobo,buffalo,bustard,caribou,carp,catfish,
chamois,chick,chinchilla,cicada,clam,cod,condor,crane,cricket,curlew,donkey,dormouse,dove,dromedary,
eagle,echidna,elk,ermine,ferret,finch,fly,gazelle,gecko,gerbil,gibbon,goldfinch,gopher,grouse,guppy,
haddock,hamster,hare,hawk,heron,herring,ibex,iguana,jackal,jaguar,jay,koala,krill,lamb,lark,lemming,
lemur,leopard,limpet,lizard,llama,lobster,locust,loon,lynx,mackerel,magpie,mallard,mammoth,mantis,
marmot,meerkat,mink,mole,moose,moth,mullet,myna,newt,ocelot,opossum,orca,osprey,otter,owl,oyster,
panda,panther,parakeet,partridge,peacock,pelican,pigeon,pike,platypus,polecat,porcupine,porpoise,
possum,puffin,puma,quail,raccoon,ram,raven,ray,reindeer,rhino,robin,sable,salmon,sardine,scallop,
scorpion,seal,shrew,shark,skink,skunk,sloth,snail,sole,starfish,stoat,stork,sturgeon,swan,tapir,
tern,toad,tortoise,toucan,trout,tuna,turkey,viper,vole,vulture,walrus,wasp,weasel,weevil,wolf,
wombat,wren,yak,zebu,anchor,anvil,awning,bagpipe,banjo,barbell,barrel,baton,beaker,bell,bellows,
bench,binder,blazer,blimp,bolt,bonnet,bow,brace,brassiere,brick,brooch,bucket,buckle,buzzer,can,
candelabra,cannon,canoe,canister,cape,carafe,carpet,cart,castanet,catapult,casket,cement,cello,
chain,chalk,chime,cigar,clamp,cloak,clock,clogs,coffin,comb,compass,cork,corsage,coupler,crate,
cravat,crown,crutch,cuff,curtain,cymbal,dagger,dial,diaper,disc,dolly,drill,drum,duct,fan,faucet,
fence,flask,flute,flyer,foil,fork,frame,funnel,gavel,gear,glove,goggles,grate,grill,guitar,gun,
halter,handle,hardhat,harp,hatchet,helmet,hinge,hoe,hood,hook,hoop,hose,igloo,inkwell,iron,jack,
jacket,jar,jeans,jug,kettle,kite,ladder,ladle,lamp,lance,lantern,latch,lens,lid,lighter,lock,
loom,lure,magnet,manhole,marble,mask,mat,medal,mesh,microscope,mitt,mop,mortar,nail,net,newspaper,
nozzle,ornament,oar,oven,paddle,pail,pallet,parachute,paste,peg,pen,pencil,pick,piano,pillar,pin,
pipe,piston,plank,plate,pliers,plug,poncho,poster,pot,press,pulley,pump,quill,rack,rake,razor,reef,
relay,ribbon,rifle,ring,rivet,robe,rod,rope,router,ruler,sack,saddle,sail,saw,scale,scarf,sceptre,
scraper,screw,scythe,shaft,shaker,sheath,shears,shield,shoe,shovel,sieve,sink,skate,skillet,sleeve,
sling,snowshoe,sock,spade,spear,spindle,sponge,spool,spoon,spring,sprocket,stamp,staple,statue,stool,
straw,suit,switch,syringe,tack,tank,tarp,tent,thimble,ticket,tie,tile,tire,tongs,torch,trap,tray,
trowel,trumpet,tube,tunic,urn,valve,vase,vest,vise,wand,washer,wedge,wheel,whistle,wick,wire,yoke,
zipper'''


def log(message):
    stamp = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
    print(stamp, message, flush=True)
    with (OUT / 'runtime.log').open('a', encoding='utf-8') as stream:
        print(stamp, message, file=stream, flush=True)


def centre_prepare(archive):
    parents = {folder.name:verified(archive, folder, ('case_results.json', 'conclusion.json', 'questions.jsonl', 'protocol.json'))
               for folder in (READINESS, TARGETED)}
    queries = []
    topics = ('典型色','异色物对','无档案颜色','物义','人类补采','Harris','Bramão','Norlund','Nagai','Palmer Schloss','Tanaka','Presnell','Gibson')
    for field, value in [('method',METHOD), ('method', METHOD.replace('.v2', '.v1')), *(('q', term) for term in topics)]:
        matches = {}
        offset = 0
        while True:
            page = archive.request('/runs?' + urlencode({field:value,'offset':offset,'limit':200}))
            for r in page['items']:
                matches[r['id']] = r['plan']['analysis']['method_version']
            offset += len(page['items'])
            if offset >= page['total'] or not page['items']:
                break
        if len(matches) != page['total']:
            raise ValueError('Incomplete archive query')
        queries.append({'field':field,'query':value,'matches':matches})
    if queries[0]['matches']:
        raise ValueError('Exact analysis already registered')
    save(OUT / 'centre-search.json', {'parents':parents,'queries':queries})
    plan = read(TARGETED / 'protocol.json')
    if file_sha(MODEL / 'tokenizer.json') != plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer mismatch')
    selection = {'parents':parents, 'unchanged_model_material_gates':GATES, 'previous_approval_sha256':file_sha(APPROVED),
                 'priority':PRIORITY, 'old_semantic_review':REVIEW, 'source_review':LEADS,
                 'prospect_bank_sha256':digest(PROSPECTS), 'prospects':'manual dictionary lookup proposals, no hue labels',
                 'no_recruiting_or_model_execution':True,
                 'v1_technical_retry':{'prior_run':RUN.removesuffix('v2')+'v1',
                                       'cause':'Archived rows use positions for the prompt layout; v1 summary looked for layout.',
                                       'analysis_inputs_and_gates_changed':False}}
    plan.update(title='无档案颜色 · 旧物义复核和只看物名的人类补采准备',
                objective='复核旧色票对象及优先类别拟补物名，准备私有人类自由答色的审批方案。',
                principle='旧物义先校正，重新检查别名、历史家族和双句式 token 布局。按词义匹配的物对缺口制定材料计划。',
                hypothesis='如果常见短物名在旧档中的候选多数重复或多义，需要按分桶补独立物名与可检验的首色票。',
                alternatives='外部公开材料已足够，或者名长、类别、语境、部位及提示方式造成表观典型色差异。',
                criteria='材料确认条件沿用 64 个独立家族、24 对形状对照和既有评分门。人类采集只提交审批。')
    plan['analysis'].update(method_version=METHOD, code_sha256=file_sha(Path(__file__)), selection=selection,
                            scoring_sha256=digest(selection))
    validate_plan(plan)
    save(OUT / 'protocol.json', plan)
    for source in (TARGETED / 'questions.jsonl', Path(__file__)):
        shutil.copyfile(source, OUT / source.name)
    preflight = archive.preflight(plan)
    source_run = parents[TARGETED.name]['run_id']
    if not any(r['run_id'] == source_run and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Parent acquisition lineage missing')
    save(OUT / 'preflight.json', preflight)
    reg = archive.start(preflight, RUN, 'analysis_only', '定向复核旧词义并审核补材容量和候选污染。', source_run)
    if reg['plan_sha'] != digest(plan):
        raise ValueError('Wrong live registered plan')
    save(OUT / 'registration.json', reg)


def lexicon():
    senses, nouns = {}, {}
    with ZipFile(WORDNET / 'wordnet.zip') as dataset:
        for line in dataset.read('wordnet/index.noun').decode('ascii').splitlines():
            if line and not line.startswith(' '):
                cols = line.split()
                nouns[cols[0]] = cols[-int(cols[2]):]
        for line in dataset.read('wordnet/data.noun').decode('ascii').splitlines():
            if line and not line.startswith(' '):
                fields, gloss = line.split('|', 1)
                cols = fields.split()
                n = int(cols[3], 16)
                senses[cols[0]] = {'category':cols[1], 'gloss':gloss.strip(),
                                   'synonyms':[name_key(cols[4 + i*2].replace('_',' ')) for i in range(n)]}
    return nouns, senses


def audit_rows():
    from transformers import AutoTokenizer

    primary, inflections, attrs, old, old_senses, old_parents, old_tails = exposure_graph()
    index, senses = lexicon()
    previous = read(READINESS / 'case_results.json')
    picked = [r for r in previous if not r['exclusions'] and r['mode'] == 'direct_reference']
    if set(REVIEW) != {r['name'] for r in picked}:
        raise ValueError('Prior direct rows changed')
    reviewed = []
    for row in picked:
        name = row['name']
        key = name.replace(' ', '_')
        definition, status, reason = REVIEW[name]
        senses_of_name = set(index.get(key, ()))
        if name == 'shoes':
            senses_of_name.update(index.get('shoe', ()))
        for inflection in inflections.get(key, ()):
            senses_of_name.update(index.get(inflection, ()))
        choices = [oid for oid in sorted(senses_of_name) if definition in senses[oid]['gloss']]
        resolved = choices[0] if len(choices) == 1 else None
        anchors = {'chick':'young bird', 'locust':'migratory grasshoppers','cigar':'roll of tobacco'}
        if resolved is None and (name in anchors or status == 'referent_correction'):
            raise ValueError(f'Could not uniquely check {name}: {choices}')
        category, parents = attrs.get(resolved, (None, []))
        aliases = senses[resolved]['synonyms'] if resolved else []
        alias_hits = sorted(set(aliases) & old)
        parent_hits = sorted(set(parents) & old_parents)
        if name == 'duckling' and 'duck' in old:
            alias_hits.append('duck (same animal at another age)')
        evidence = {'previous':row, 'meaning_review':status, 'reason':reason,
                    'old_gloss':senses[row['sense']]['gloss'], 'resolved_sense':resolved, 'resolved_category':category,
                    'resolved_gloss':senses[resolved]['gloss'] if resolved else None,
                    'aliases_hit_history':alias_hits, 'resolved_sense_hit_history':resolved in old_senses,
                    'canonical_parent_hits_history':parent_hits, 'newly_admitted':False}
        reviewed.append(evidence)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    fresh = {name_key(s) for s in PROSPECTS.replace('\n', '').split(',')} - {''}
    prospects = []
    for name in sorted(fresh):
        sense = primary.get(name.replace(' ', '_'))
        category, parents = attrs.get(sense, (None, []))
        layout = tokenize(tokenizer, name) if category in ('05','06') else None
        if not layout or (category, layout[0][0]) not in PRIORITY:
            continue
        if layout[0][0] != layout[1][0]:
            raise ValueError('Priority token lengths differ across frames')
        aliases = senses[sense]['synonyms']
        family_keys = {f'parent:{i}' for i in parents} | {f'name:{alias}' for alias in aliases}
        family_keys.add(f'sense:{sense}')
        reasons = []
        if name in old or set(aliases) & old:
            reasons.append('historical_exact_or_synonym')
        if sense in old_senses or set(parents) & old_parents or name in old_tails:
            reasons.append('historical_direct_family')
        if any(re.search(rf'\b{re.escape(cue)}\b', name) for cue in CUES if len(cue)>=4):
            reasons.append('name_contains_colour_cue')
        prospects.append({'name':name, 'category':category, 'token_length':layout[0][0], 'layout':layout,
                          'sense':sense, 'other_noun_sense_count':len(index[name.replace(' ', '_')]) - 1,
                          'gloss':senses[sense]['gloss'], 'family_keys':sorted(family_keys),
                          'exclusions':reasons, 'status':'proposal_only_no_colour_or_sense_votes'})
    return reviewed, prospects, len(old), len(fresh)


def packing(prospects):
    # A concrete greedy set proves how many provisional distinct-family names can be approached.
    # It deliberately does not estimate human acceptance or silently resolve ambiguous referents.
    chosen = defaultdict(list)
    reserved = set()
    cross_group_removals = []
    for row in sorted(prospects, key=lambda r: (PRIORITY.index((r['category'], r['token_length'])),
                                                 r['other_noun_sense_count'], r['name'])):
        if row['exclusions']:
            continue
        family = set(row['family_keys'])
        if family & reserved:
            cross_group_removals.append(row['name'])
            continue
        chosen[(row['category'], row['token_length'])].append(row['name'])
        reserved.update(family)
    return [{'category':category, 'noun_tokens_both_frames':n,
             'token_priority_candidates':sum((r['category'],r['token_length']) == (category,n) for r in prospects),
             'before_family_dedup':sum((r['category'],r['token_length']) == (category,n) and not r['exclusions'] for r in prospects),
             'mechanical_disjoint_prospects':chosen[category,n]}
            for category,n in PRIORITY], cross_group_removals


def power_examples():
    n = 40
    # For planning only, the strongest competitor and all other answers are two categories.
    # Treating all other answers as one possible competing hue is conservative.
    output = []
    for p, q in ((.60,.25),(.65,.20),(.70,.20),(.75,.15)):
        s = 1-p-q
        pass_p = 0.
        for a in range(24, n + 1):
            for b in range(n-a+1):
                c = n-a-b
                if a-max(b,c) >= 8:
                    pass_p += comb(n,a)*comb(n-a,b)*p**a*q**b*s**c
        output.append({'true_modal':p, 'primary_competitor':q, 'other':s, 'pass_probability_lower_if_iid':pass_p})
    return output


def summarize(rows, prospects, exposed, inspected):
    packing_rows, collisions = packing(prospects)
    for bucket in packing_rows:
        category, n = bucket['category'], bucket['noun_tokens_both_frames']
        old = [r for r in rows if r['resolved_category'] == category
               and r['previous']['positions'][0][0] == n and r['meaning_review'] != 'taxonomy_conflict']
        bucket['old_corrected_probe_names'] = [r['previous']['name'] for r in old]
        bucket['blocked_by_resolved_exposure'] = [r['previous']['name'] for r in old if r['aliases_hit_history']
                                                  or r['resolved_sense_hit_history'] or r['canonical_parent_hits_history']]
    return {'approved_original_gates':GATES, 'archive_exposure_names_screened':exposed,
            'old_direct_reference_rows_reviewed':len(rows),
            'referent_corrections':sorted(r['previous']['name'] for r in rows if r['meaning_review']=='referent_correction'),
            'sense_resolution_not_verified':sorted(r['previous']['name'] for r in rows if r['resolved_sense'] is None),
            'fresh_dictionary_names_considered':inspected, 'priority_buckets':packing_rows,
            'mechanical_family_collisions':collisions, 'planning_per_item_vote_gate_sensitivity':power_examples(),
            'new_admitted_families':0, 'new_admitted_shape_pairs':0,
            'pending_human_approval':True, 'participants_recruited':0, 'human_votes_collected':0,
            'roster_frozen':False, 'model_forwards':0, 'gpu_seconds':0,
            'status':'public_references_insufficient_human_proposal_only'}


def calculate():
    log('Reviewing prior 18 referents and priority prospect categories. CPU tokenizer only.')
    rows, prospects, exposed, inspected = audit_rows()
    summary = summarize(rows, prospects, exposed, inspected)
    save(OUT / 'case_results.json', {'old_referents':rows,'prospect_bank':prospects,'public_sources':LEADS})
    save(OUT / 'conclusion.json', summary)
    log('Old sense and candidate layout check completed. Human recruitment and model compute unused.')
    print(summary, flush=True)


def finish(center, archive):
    data = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
            'protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script',
            'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
            '人类物名自由答色补采-待审批.md':'reproducibility', 'first-attempt.json':'reproducibility'}
    manifest = OUT / 'archive-files.json'
    save(manifest, {'schema':'research_test_files.v1', 'files':[{'path':n,'role':role,'retention':'core'} for n,role in data.items()]})
    receipt_path = OUT / 'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(
        RUN,manifest,'completed','完成 CPU 物义和材料缺口筛查。人类补采待审批，模型未启动。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Archive verify failed')
    readback(center, OUT, RUN, receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],len(receipt['artifacts']),flush=True)


def record_first_failure(center, archive):
    prior_run = read(PREVIOUS/'registration.json')['id']
    assert prior_run == RUN.removesuffix('v2') + 'v1'
    archived_script = PREVIOUS / Path(__file__).name
    assert file_sha(archived_script) == read(PREVIOUS/'protocol.json')['analysis']['code_sha256']
    error = {'failed_stage':'summary', 'exception':"KeyError: 'layout'",
             'cause':'Archived cases store the position data under positions.',
             'gpu_seconds':0, 'model_forwards':0, 'human_votes_collected':0}
    receipt_path = PREVIOUS/'server-receipt.json'
    if not receipt_path.exists():
        save(PREVIOUS/'failure.json', error)
        with (PREVIOUS/'runtime.log').open('a', encoding='utf-8') as stream:
            print(error, file=stream, flush=True)
    files = {'questions.jsonl':'questions','protocol.json':'protocol','runtime.log':'log',
             archived_script.name:'script','failure.json':'results','registration.json':'reproducibility',
             'centre-search.json':'reproducibility','preflight.json':'reproducibility'}
    manifest = PREVIOUS/'archive-files.json'
    save(manifest, {'schema':'research_test_files.v1', 'files':[{'path':name,'role':role,'retention':'core'}
                                                                for name,role in files.items()]})
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(
        prior_run,manifest,'failed','CPU 汇总使用了错误的档案字段名，保留错误并在 v2 对同样材料重算。')
    assert receipt['readback_verified'] and receipt['missing_core_roles'] == ['case_results']
    readback(center, PREVIOUS, prior_run, receipt)
    save(OUT/'first-attempt.json',{'run_id':prior_run,'receipt_sha256':receipt['receipt_sha256'],'failure':error})


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('audit','archive'))
    stage = parser.parse_args().stage
    checked_dir(OUT, 96 * 2**20, operation='无档案颜色物义核验与人类补材审批准备')
    center, archive = Center(CENTER,TOKEN_FILE), Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if stage == 'audit':
        if not (OUT / 'first-attempt.json').exists():
            record_first_failure(center, archive)
        if not (OUT / 'registration.json').exists():
            centre_prepare(archive)
        if not (OUT / 'conclusion.json').exists():
            calculate()
    else:
        finish(center, archive)


if __name__ == '__main__':
    main()
