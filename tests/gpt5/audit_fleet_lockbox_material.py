"""Audit draft bird items against taxonomic crosswalks and retained project exposure."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from prepare_fleet_work_unit_approval import OUT, ROOT, RESULT, checked_dir, read, save, sha
from bird_spectrum_rows import rows, sheets, strings


AUDIT = OUT/'exposure-audit-v2'
SOURCE = AUDIT/'sources'
LANES = ('goodfire','colour-memory')
BINOMIAL = re.compile(r'[a-z]{3,} [a-z]{3,}')
CJK = re.compile(r'[\u3400-\u9fff]')
INPUT_FIELDS = ('actual_input','prompt','text','input','question','family_id','taxon','noun')
OPEN_SPLITS = {'discovery','train','open','open-discovery','calibration','pilot'}
SEALED_SPLITS = {'lockbox','lockbox_frame','heldout','held-out','confirm','confirmation','blind','blind_test','test','validation'}
CONCEPT_CHANGES = {
    'xenops minutus':('historical_split','https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2024/'),
    'celeus undatus':('historical_lump','https://www.museum.lsu.edu/~Remsen/SACCprop1027.htm'),
}


def normalized(value):
    form = unicodedata.normalize('NFKD', value.casefold())
    form = ''.join(c for c in form if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[^\W_]+', form))


def table(path, name):
    with ZipFile(path) as workbook:
        entry = sheets(workbook)[name]
        yield from rows(workbook, entry, strings(workbook))


def taxonomy():
    local = read(RESULT/'bird_multisource_v1/taxonomy.json')
    aliases = defaultdict(set)
    for canonical, alternatives in local['original_by_standard'].items():
        aliases[canonical].update(v for v in alternatives if BINOMIAL.fullmatch(v))
    crosswalk = list(table(SOURCE/'ioc-crosswalk.xlsx','IOC_15.2_vs_other_lists'))[1:]
    candidates, by_ioc = defaultdict(set), defaultdict(set)
    for _, row in crosswalk:
        if len(row) < 16 or row[2] != 'species':
            continue
        ioc = normalized(row[1])
        if not BINOMIAL.fullmatch(ioc):
            continue
        for column in (1,4,6,7,9,10,11,12,13,14,15):
            # Compound entries are left unresolved; splitting into tokens can invent an identity.
            name = normalized(row[column])
            if BINOMIAL.fullmatch(name):
                candidates[name].add(ioc)
                by_ioc[ioc].add(name)
    common = defaultdict(set)
    for _, row in table(SOURCE/'ioc-multilingual.xlsx','List'):
        if len(row) >= 8:
            ioc = normalized(row[3])
            if ioc in by_ioc:
                common[ioc].update(normalized(x) for x in [row[4], row[6], row[7]] if normalized(x))
    complexes = defaultdict(set)
    with (SOURCE/'ebird.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            grouping = re.fullmatch(r'([A-Za-z]+) [a-z]+ \[([a-z]+) Group\]',row['SCIENTIFIC_NAME'])
            if row['CATEGORY'] == 'issf' and grouping:
                legacy = (grouping[1]+' '+grouping[2]).lower()
                complexes[legacy].add(row['SCIENTIFIC_NAME'])
            if row['CATEGORY'] == 'species':
                name = normalized(row['SCIENTIFIC_NAME'])
                for ioc in candidates.get(name, set()) | ({name} if name in by_ioc else set()):
                    common[ioc].add(normalized(row['COMMON_NAME']))
    return aliases, candidates, by_ioc, common, complexes, local


def build_audit(items):
    aliases, lookup, by_ioc, common, complexes, local = taxonomy()
    results = []
    for lane in LANES:
        for item in items[lane]:
            name = normalized(item['taxon'])
            linked = {name, *aliases[name]}
            if name in local['genus_transfers']:
                linked.add(local['genus_transfers'][name])
            targets = set().union(*(lookup[n] for n in linked))
            canonical = next(iter(targets)) if len(targets) == 1 else None
            alternative = by_ioc[canonical] if canonical else set()
            # One-to-many taxonomy is visible but gets no exact colour join.
            collisions = sorted(n for n in alternative if len(lookup[n]) != 1)
            unambiguous = linked | (alternative - set(collisions))
            genera = {n.split()[0] for n in unambiguous}
            narrowed = sorted(complexes[name])
            change = CONCEPT_CHANGES.get(name)
            results.append({'lane':lane,'item_id':item['item_id'],'input_taxon':name,'canonical_ioc':canonical,
                            'lookup_candidates':sorted(targets),'scientific':sorted(unambiguous),
                            'possible_broader_aliases':sorted(set(collisions)|({*narrowed} if not canonical else set())),
                            'concept_change':{'kind':change[0],'source':change[1]} if change else None,
                            'associated_taxonomic_groups':narrowed,'common':sorted(common[canonical]) if canonical else [],
                            'genera':sorted(genera),'prompt_hits':[], 'memo_mentions':[], 'cross_panel_genera':[]})
    groups = {lane:set().union(*(set(r['genera']) for r in results if r['lane']==lane)) for lane in LANES}
    shared = groups[LANES[0]] & groups[LANES[1]]
    for row in results:
        row['cross_panel_genera'] = sorted(shared & set(row['genera']))
    return results


def actual_prompt_records():
    exposed = read(RESULT/'fresh_bird_identity_v1/exposure-files.json')
    checked, missing = {}, []
    for receipt_file in sorted((RESULT/'routine-work').glob('*/server-receipt.json')):
        folder = receipt_file.parent.name
        if folder in exposed:
            continue
        receipt = read(receipt_file)
        if receipt.get('archive_state') != 'server_verified':
            continue
        files = {field['name']:field['sha256'] for field in receipt.get('artifacts',[])
                 if field.get('availability')=='uploaded'}
        if {'questions.jsonl','case_results.jsonl'} <= files.keys():
            exposed[folder] = {'q':files['questions.jsonl'],'a':files['case_results.jsonl'],'run':receipt['run_id']}
    for folder, meta in exposed.items():
        path = RESULT/'routine-work'/folder
        q, a = path/'questions.jsonl', path/'case_results.jsonl'
        if not q.is_file() or not a.is_file() or sha(q)!=meta['q'] or sha(a)!=meta['a']:
            missing.append({'run':meta['run'],'reason':'固定提示词或逐题结果缺失／SHA-256 不符'})
            continue
        valid = set()
        with a.open(encoding='utf-8-sig') as stream:
            for line in stream:
                item=json.loads(line)
                if isinstance(item.get('output'),str) or item.get('generated_ids'):
                    valid.add(item['case_id'])
        checked[q] = (valid, meta['run'])
    return checked, missing


def candidates_for_path(path):
    parts = {p.casefold() for p in path.relative_to(RESULT).parts}
    return not parts & {OUT.name, 'routine-work', 'gpt5_temp', 'originals', 'shards', 'private-lockbox-inputs'} and not any(
        'lockbox' in p or 'sealed' in p or 'holdout' in p or 'heldout' in p for p in parts)


def input_rows(path, verified_case_ids=None):
    with path.open(encoding='utf-8-sig') as stream:
        for number,line in enumerate(stream,1):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if not isinstance(value,dict):
                continue
            split = str(value.get('split', '')).casefold()
            if split in SEALED_SPLITS or value.get('sealed') is True:
                continue
            if verified_case_ids is not None:
                if value.get('case_id') not in verified_case_ids:
                    continue
            elif split not in OPEN_SPLITS:
                continue
            text = normalized(' '.join(value[k] for k in INPUT_FIELDS if isinstance(value.get(k),str)))
            if text:
                yield number,text


def exposure(rows_to_audit, frames=None):
    terms = defaultdict(list)
    for row in rows_to_audit:
        group_names = [normalized(x) for x in row['associated_taxonomic_groups']]
        for kind, names in [('scientific', row['scientific']),('taxonomy_group',group_names),
                            ('name',row['common']),('genus',row['genera'])]:
            for name in names:
                terms[name].append((row,kind))
    unicode_names = [t for t in terms if CJK.search(t)]
    word_names = [t for t in terms if t not in unicode_names]
    compiled = re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(t) for t in sorted(word_names,key=len,reverse=True))+r')(?!\w)')
    def hits(text):
        matches = {m.group() for m in compiled.finditer(text)}
        matches.update(term for term in unicode_names if term in text)
        # A longer name consumes the genus substring. Exact-name evidence is stronger here.
        return matches
    old, missing = actual_prompt_records()
    evidence = []
    frame_hits = defaultdict(list)
    if frames is None:
        frames = {}
        for lane in LANES:
            inputs = read(OUT/'private-lockbox-inputs'/(lane+'.items.json'))
            fragments = {tuple(map(normalized,r['text'].split(r['taxon'],1))) for r in inputs}
            if len(fragments)!=1:
                raise ValueError('候选题型须各自保存完整句式规则')
            prefix,suffix = next(iter(fragments))
            frames[lane] = re.compile(re.escape(prefix)+r' [\w]+(?: [\w]+){0,5} '+re.escape(suffix))
    local = [p for p in RESULT.rglob('questions.jsonl') if candidates_for_path(p)]
    for path in sorted(set(local)|old.keys()):
        ids, registered = old.get(path,(None,None))
        n = 0
        for line,text in input_rows(path,ids):
            n += 1
            reference = path.relative_to(ROOT).as_posix()
            for lane,frame in frames.items():
                if frame.search(text) and len(frame_hits[lane])<30:
                    frame_hits[lane].append({'path':reference,'line':line})
            for name in hits(text):
                for row,kind in terms[name]:
                    hit = {'kind':kind,'name':name,'path':reference,'line':line,'registered_run':registered}
                    if len(row['prompt_hits']) < 30:
                        row['prompt_hits'].append(hit)
        if n:
            evidence.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'eligible_lines':n,'run':registered})
    for memo in [ROOT/f'research/{name}/docs/AGI_{label}_MEMO.md' for name,label in (('gpt5','GPT5'),('glm5','GLM5'),('claude','CLAUDE'))]:
        if not memo.is_file():
            continue
        with memo.open(encoding='utf-8-sig') as stream:
            for line, text in enumerate(stream, 1):
                for name in hits(normalized(text)):
                    for row, kind in terms[name]:
                        if len(row['memo_mentions']) < 24:
                            row['memo_mentions'].append({'kind':kind,'name':name,'path':memo.relative_to(ROOT).as_posix(),'line':line})
        evidence.append({'path':memo.relative_to(ROOT).as_posix(),'sha256':sha(memo),'eligible_lines':None,'run':None})
    return evidence, missing, {lane:frame_hits[lane] for lane in LANES}


def main():
    checked_dir(AUDIT,128*2**20,operation='两组私有题族和别名审计')
    inputs = {lane:OUT/'private-lockbox-inputs'/(lane+'.items.json') for lane in LANES}
    items = {lane:read(path) for lane,path in inputs.items()}
    audit = build_audit(items)
    evidence, missing, frame_hits = exposure(audit)
    for row in audit:
        if row['prompt_hits']:
            status = 'possible_prior_prompt_exposure'
        elif row['cross_panel_genera']:
            status = 'cross_panel_genus_collision'
        elif not row['canonical_ioc'] or row['possible_broader_aliases'] or row['concept_change']:
            status = 'taxonomy_needs_adjudication'
        elif row['memo_mentions']:
            status = 'memo_mention_needs_review'
        else:
            status = 'no_hit_in_searched_materials'
        row['status'] = status
    save(AUDIT/'candidate-identity-audit.private.json',audit)
    save(AUDIT/'exposure-sources.json',{'local_evidence':evidence,'missing_local_files':missing,
        'center_index_sha256':sha(AUDIT/'center-index.json'), 'input_sha256':{lane:sha(path) for lane,path in inputs.items()},
        'taxonomic_sha256':{name:sha(SOURCE/name) for name in ('ioc-crosswalk.xlsx','ioc-multilingual.xlsx','ebird.csv')},
        'sealed_excluded':True,'pretraining_exposure_unknown':True})
    summary = {lane:dict(Counter(r['status'] for r in audit if r['lane']==lane)) for lane in LANES}
    save(AUDIT/'exposure-summary.json',{'by_lane':summary,'scanned_sources':len(evidence),'missing_source_runs':len(missing),
        'actual_prompt_files':sum(bool(e['run']) for e in evidence),'open_prompt_lines':sum(e['eligible_lines'] or 0 for e in evidence),
        'exact_draft_frame_hits':frame_hits})
    print(json.dumps(summary,ensure_ascii=False), 'sources',len(evidence), 'missing',len(missing),flush=True)


if __name__ == '__main__':
    main()
