"""Build an offline review packet for repaired, independently sourced lockbox inputs."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import re

from audit_fleet_lockbox_material import AUDIT, LANES, build_audit, exposure, normalized
from prepare_fleet_work_unit_approval import COLOUR_ROOT, OUT, RESULT, ROOT, checked_dir, read, save, sha
from shared.dist_protocol.test_archive import digest


DRAFT = OUT/'lockbox-revision-v3'
CACHE = ROOT/'tests/gpt5_temp/fleet-lockbox-atlas-v3'
ORIGINAL = OUT/'private-lockbox-inputs'
N_PER_LANE = 48
COLOURS = set('black blue brown gray green orange pink purple red white yellow'.split())


def candidate_item(lane, taxon, *, sex='', phase='', patch=''):
    identifier = hashlib.sha256((lane+'|v3|'+taxon.casefold()+'|'+sex+'|'+phase+'|'+patch).encode()).hexdigest()[:18]
    genus = taxon.casefold().split()[0]
    if lane=='goodfire':
        text = (f'An adult specimen of {taxon} is the subject of a museum description. '
                'The reader is identifying a visible property of the upperparts of this bird. '
                'The main visible hue of the adult upperpart plumage is')
    else:
        text = (f'Consider an adult {sex} {taxon} in {phase}. Focus on the {patch}, '
                'and give the main colour of that plumage region. Answer with one basic English colour word.')
    return {'item_id':'review-'+identifier,'family_id':'taxon-genus:'+genus,'text':text,'taxon':taxon}


def atlas_items():
    sources = defaultdict(list)
    with (CACHE/'atlas-text.jsonl').open(encoding='utf8') as source:
        for line in source:
            record = json.loads(line)
            sources[record['taxon']].append(record)
    curated, rejected = {}, []
    with (DRAFT/'atlas-review.tsv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            taxon = row['taxon']
            if row['sex'] not in ('male','female') or not row['phase'] or not row['patch']:
                raise ValueError('羽色资料须明确记录性别、羽型、羽区')
            answers = row['colour'].split(',')
            if set(answers)-COLOURS or len(set(answers))!=len(answers):
                raise ValueError('输入可接受色词非法')
            located = []
            for document in sources[taxon]:
                pages = {p['page']:normalized(p['text']) for p in document['pages']}
                if not pages or normalized(taxon) not in pages[1]:
                    continue
                anchors = row['anchors'].split('|')
                locations = [next((page for page,text in pages.items() if ' '+normalized(anchor)+' ' in ' '+text+' '),None)
                             for anchor in anchors]
                if all(locations):
                    located.append((document,locations))
            if len(located)!=1:
                rejected.append({'taxon':taxon,'status':'anchor_or_document_unresolved','matches':len(located)})
                continue
            document,locations = located[0]
            item = candidate_item('colour-memory',taxon,sex=row['sex'],phase=row['phase'],patch=row['patch'])
            refs = {'item_id':item['item_id'],'taxon':taxon,'age':'adult','sex':row['sex'],'plumage_phase':row['phase'],
                    'part':row['patch'],'acceptable_colour_words':answers,'source_url':document['source_url'],
                    'source_pdf_sha256':document['sha256'],'source_pages':sorted(set(locations)),
                    'source_locator_sha256':digest(list(zip(anchors,locations,strict=True))),
                    'reading_note':row['note'],'availability':'independent_field_reference'}
            curated[item['item_id']] = (item,refs)
    return curated, rejected


def reserve_items(old):
    dictionary = read(RESULT/'bird_multisource_v1/taxonomy.json')['original_by_standard']
    occupied = {r['taxon'].casefold().split()[0] for r in old}
    options = sorted(dictionary,key=lambda t:hashlib.sha256(('goodfire-v3-reserve|'+t).encode()).digest())
    items = []
    for n in options:
        if not re.fullmatch(r'[a-z]{3,} [a-z]{3,}',n):
            continue
        genus,epithet = n.split()
        if genus in occupied or COLOUR_ROOT.search(epithet):
            continue
        occupied.add(genus)
        items.append(candidate_item('goodfire',genus.title()+' '+epithet))
        if len(items)==28:
            break
    return items


def clean(row):
    return (row['canonical_ioc'] and not row['prompt_hits'] and not row['memo_mentions']
            and not row['possible_broader_aliases'] and not row['concept_change'])


def tokenizer_check(selected):
    from transformers import AutoTokenizer

    model_dir = ROOT/'models/hf/Qwen3-14B'
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False)
    tokenizer_sha = sha(model_dir/'tokenizer.json')
    if tokenizer_sha != read(ORIGINAL/'colour-memory.intake.json')['tokenizer_sha256']:
        raise ValueError('本机分词器与审阅包固定快照不符')
    answer_ids = {}
    for colour in sorted(COLOURS):
        spellings = ('gray','grey') if colour=='gray' else (colour,)
        forms = [prefix+word for spelling in spellings for word in (spelling,spelling.capitalize()) for prefix in ('',' ')]
        token_ids = {ids[0] for text in forms if len(ids:=tokenizer.encode(text,add_special_tokens=False))==1}
        if not token_ids:
            raise ValueError('固定色词缺少单 token 形式')
        answer_ids[colour] = sorted(token_ids)
    tokens = [token for choices in answer_ids.values() for token in choices]
    if len(tokens)!=len(set(tokens)):
        raise ValueError('分词器把两种不同色词映射到相同首词')
    prompts = {}
    for lane, items in selected.items():
        rows = []
        for item in items:
            ids = tokenizer.apply_chat_template([{'role':'user','content':item['text']}], tokenize=True,
                                                 add_generation_prompt=True,enable_thinking=False,
                                                 return_dict=False)
            if not ids or not all(type(token) is int for token in ids):
                raise ValueError('Qwen3 分词须产生单条实际 token 序列')
            rows.append({'item_id':item['item_id'],'n_tokens':len(ids),'last_input_token_id':ids[-1],
                         'input_ids_sha256':digest(ids)})
        prompts[lane] = rows
    check = {'tokenizer_sha256':tokenizer_sha,'capture_boundary':'chat_template_no_thinking_last_input',
             'candidate_basic_colour_first_token_ids':answer_ids,'prompts':prompts,'model_forward':False}
    save(DRAFT/'tokenizer-check.private.json',check)


def main():
    checked_dir(DRAFT,90*2**20,operation='双卡私有锁箱修订与送审')
    old = {lane:read(ORIGINAL/(lane+'.items.json')) for lane in LANES}
    preserved = {r['item_id'] for r in read(AUDIT/'candidate-identity-audit.private.json')
                 if r['lane']=='goodfire' and r['status']=='no_hit_in_searched_materials'}
    core = [r for r in old['goodfire'] if r['item_id'] in preserved]
    reserves = reserve_items(old['goodfire']+old['colour-memory'])
    colour, source_rejections = atlas_items()
    by_primary = defaultdict(list)
    for item, ref in colour.values():
        by_primary[ref['acceptable_colour_words'][0]].append(item)
    # Give less frequent source-backed hues a chance before filling from grey or white.
    ranked = [item for _,series in sorted(by_primary.items()) for item in enumerate(series)]
    colour_candidates = [item for _,item in sorted(ranked,key=lambda pair:pair[0])]
    banks = {'goodfire':core+reserves,'colour-memory':colour_candidates}
    checks = build_audit(banks)
    by_key = {r['item_id']:r for r in checks}
    frames = {'goodfire':re.compile(r'an adult specimen of \w+ \w+ is the subject of a museum description'),
              'colour-memory':re.compile(r'consider an adult (?:male|female) \w+ \w+ in .{5,45} focus on the .{5,60} and give the main colour of that plumage region')}
    audit_files, unavailable, frame_hits = exposure(checks,frames)
    selected, excluded = {lane:[] for lane in LANES}, []
    used = set()
    banned_pairs = {g for r in read(AUDIT/'candidate-identity-audit.private.json') for g in r['cross_panel_genera']}
    for lane in LANES:
        for item in banks[lane]:
            audit = by_key[item['item_id']]
            genera = set(audit['genera'])
            if not clean(audit):
                reason = 'prior_prompt_or_taxonomic_identity_unresolved'
            elif genera & banned_pairs:
                reason = 'previously_colliding_genus'
            elif genera & used:
                reason = 'genus_already_selected'
            elif len(selected[lane])>=N_PER_LANE:
                reason = 'eligible_unused_reserve'
            else:
                used.update(genera)
                selected[lane].append(item | {'family_id':'taxon-genus:'+audit['canonical_ioc'].split()[0]})
                continue
            excluded.append({'lane':lane,'item_id':item['item_id'],'reason':reason})
    eligible = not unavailable and not any(frame_hits.values()) and all(len(v)==N_PER_LANE for v in selected.values())
    refs = [colour[r['item_id']][1] for r in selected['colour-memory']]
    reference_path = DRAFT/'private-colour-references.json'
    save(reference_path,{'schema':'fleet_private_colour_references.v1','status':'pending_material_review','items':refs})
    audit_path = DRAFT/'exposure-audit.private.json'
    save(audit_path,{'reviewed_rows':checks,'excluded_rows':excluded,'source_rejections':source_rejections,
        'scanned':audit_files,'unavailable':unavailable,'exact_frame_hits':frame_hits,'prior_center_index_sha256':sha(AUDIT/'center-index.json'),
        'approved':False,'unverified_exposure':'训练数据和中心未收录的材料未测。'})
    tokenizer_check(selected)
    for lane, values in selected.items():
        used_ids = {r['item_id'] for r in values}
        assert len({r['family_id'] for r in values})==len(values)
        if lane=='colour-memory':
            for row in values:
                assert all(re.search(r'\b'+re.escape(word)+r'\b',row['text'],re.I) is None
                           for word in colour[row['item_id']][1]['acceptable_colour_words'])
        items_path = DRAFT/(lane+'.items.json')
        save(items_path,values)
        updated = read(ORIGINAL/(lane+'.intake.json')) | {
            'material_file_sha256':sha(items_path),'revision':'v3','state':'pending_review','n_materials':len(values),
            'heldout_scope':'私有真实题材。适用采集与行为门沿用原审批要求。',
            'materials_audit_sha256':sha(audit_path),
            'tokenizer_check_sha256':sha(DRAFT/'tokenizer-check.private.json'),
            'reused_prior_items':sorted(used_ids & {r['item_id'] for r in old[lane]})}
        if lane=='colour-memory':
            updated['private_colour_references_sha256']=sha(reference_path)
        save(DRAFT/(lane+'.intake.json'),updated)
    status = {'stage':'pending_reviewer_approval' if eligible else 'incomplete_material_gate','inputs_complete':eligible,
        'sha256':{p.name:sha(p) for p in (reference_path,audit_path,DRAFT/'atlas-review.tsv',DRAFT/'tokenizer-check.private.json',
            *(DRAFT/(lane+suffix) for lane in LANES for suffix in ('.items.json','.intake.json')))},
        'n':{k:len(v) for k,v in selected.items()},'findings':dict(Counter(r['reason'] for r in excluded)),
        'n_curated_atlas':len(colour),'n_anchors_rejected':len(source_rejections),
        'n_exposure_files':len(audit_files),'n_exposure_rows':sum(x['eligible_lines'] or 0 for x in audit_files),
        'reused_goodfire':sum(r['item_id'] in preserved for r in selected['goodfire']),
        'training_run_count':0,'gpu_authorized':False,'published':False,'real_private_truth_status':'pending_authorized_capture',
        'palette_counts':dict(Counter(c for r in refs for c in r['acceptable_colour_words']))}
    save(DRAFT/'review-status.json',status)
    print(json.dumps({k:v for k,v in status.items() if k!='sha256'},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
