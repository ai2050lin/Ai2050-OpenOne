"""Reuse private audits to direct a public-source search for matched colour material."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from audit_external_human_colour_sources import OUT as EXTERNAL
from audit_frozen_colour_answer_transfer import verified
from audit_same_colour_holdout_readiness import APPROVED, FRAMES, GATES, MODEL, OUT as READINESS, WORDNET
from colour_lab_missing_acquisition_audit import CENTER, COLORS, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, readback, save, validate_plan
from run_colour_lab_site_capture import assert_closed


OUT = EXTERNAL.parent / 'same-colour-targeted-material'
METHOD = 'unaided-same-colour-targeted-material.v1'
RUN = 'unaided-same-colour-targeted-material-v1'
STASENKO_SHA = '1de9e928eef64dcfcae646c1b565aaad17f95182eab3cf66db7edc60d6844ef6'
STASENKO_URL = 'https://ars.els-cdn.com/content/image/1-s2.0-S0010945214001841-mmc1.docx'

TERMS = ('典型色', '形状对照', '异色物对', '同答一对一错', 'Stasenko', '10.1016/j.cortex.2014.05.013',
         'Edinburgh', 'Retter', 'McRae', 'Empirically grounding grounded cognition', 'Huettig Altmann')


def log(message):
    stamp = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
    print(stamp, message, flush=True)
    with (OUT / 'runtime.log').open('a', encoding='utf-8') as stream:
        print(stamp, message, file=stream, flush=True)


def prepare(archive):
    checked_dir(OUT, 128 * 2**20, operation='分桶核查无档案颜色留出材料')
    if (OUT / 'registration.json').exists():
        return
    topics = []
    for field, term in [('method', METHOD), *(('q', q) for q in TERMS)]:
        matches = {}
        offset = 0
        while True:
            page = archive.request('/runs?' + urlencode({field:term, 'offset':offset, 'limit':200}))
            for row in page['items']:
                plan = row['plan']
                matches[row['id']] = {'title':plan['title'], 'method':plan['analysis']['method_version']}
            offset += len(page['items'])
            if offset >= page['total'] or not page['items']:
                break
        if len(matches) != page['total']:
            raise ValueError('Incomplete center query')
        topics.append({'field':field, 'term':term, 'matches':matches})
    if topics[0]['matches']:
        raise ValueError('Exact audit already registered')
    parents = {p.name:verified(archive, p, ('case_results.json', 'conclusion.json', 'protocol.json', 'questions.jsonl'))
               for p in (READINESS, EXTERNAL)}
    save(OUT / 'centre-search.json', {'topics':topics, 'verified_parents':parents})
    plan = read(EXTERNAL / 'protocol.json')
    if file_sha(MODEL / 'tokenizer.json') != plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer mismatch')
    plan.update(title='无档案颜色 · 同类等长异色对缺口与逐物人类色票追溯',
                objective='列出冻结句式的真实配对缺口，核对 Stasenko 附档与按缺口找到的新来源。',
                principle='复用已核对的 tokenizer 布局。以 WordNet 类、双句式读出布局和色标分桶，计算添加一项能否多配一对，公开来源以逐物主次票核定。',
                hypothesis='补齐不同颜色的同类等长候选可以增加配对容量，分组均值和作者设定的颜色不能证明逐物颜色票。',
                alternatives='颜色源只提供诊断性、灰图或提示颜色、只报告均值、已有义项或家族已暴露。',
                criteria='仍要求至少 64 新家族及 24 对形状对照。材料不足时停在 CPU 阶段。')
    criteria = {'gates':GATES, 'frames':FRAMES, 'parents':parents, 'approval_sha256':file_sha(APPROVED),
                'source_priority':'Stasenko appendix before targeted search', 'no_model_execution':True,
                'bin_key':'WordNet lexname and exact noun length/noun end/attribute/answer positions for both frames',
                'counterfactual_bound':'One new independent name with each possible hue, holding bin and other colours fixed.'}
    plan['analysis'].update(method_version=METHOD, code_sha256=file_sha(Path(__file__)),
                            scoring_sha256=digest(criteria), selection=criteria)
    validate_plan(plan)
    save(OUT / 'protocol.json', plan)
    shutil.copyfile(EXTERNAL / 'questions.jsonl', OUT / 'questions.jsonl')
    shutil.copyfile(Path(__file__), OUT / Path(__file__).name)
    preflight = archive.preflight(plan)
    source = parents[EXTERNAL.name]['run_id']
    if not any(row['run_id'] == source and 'same_acquisition_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('Cannot verify same-acquisition parent')
    save(OUT / 'preflight.json', preflight)
    registered = archive.start(preflight, RUN, 'analysis_only', '增加严格类别与等 token 配对缺口及 Stasenko 原附档核验。', source)
    if registered['plan_sha'] != digest(plan):
        raise ValueError('Centre registered a different phase')
    save(OUT / 'registration.json', registered)


def ceiling(hues, unresolved=0):
    n = sum(hues.values()) + unresolved
    return min(n // 2, n - max(hues.values(), default=0))


def by_length():
    previous = read(READINESS / 'case_results.json')
    pending = read(EXTERNAL / 'case_results.json')
    direct, weak, missing = defaultdict(list), defaultdict(list), defaultdict(set)
    for row in previous:
        if not row['exclusions']:
            k = row['category'], tuple(map(tuple, row['positions']))
            bins = direct if row['mode'] == 'direct_reference' else weak
            bins[k].append({'name':row['name'], 'colour':row['colours'][0]})
    for row in pending:
        if not row['screening_exclusions'] and not row['already_in_previous_source_audit']:
            missing[row['category'], tuple(map(tuple, row['candidate_layout']))].add(row['name'])
    with ZipFile(WORDNET / 'wordnet.zip') as z:
        lexnames = {fields[0]:fields[1] for line in z.read('wordnet/lexnames').decode('ascii').splitlines()
                    if len(fields := line.split()) >= 2}

    bins = []
    for key in sorted(direct.keys() | weak.keys() | missing.keys()):
        category, layout = key
        reference = Counter(r['colour'] for r in direct[key])
        wide = reference + Counter(r['colour'] for r in weak[key])
        base = ceiling(reference)
        useful = [c for c in COLORS if ceiling(reference + Counter([c])) > base]
        wide_base = ceiling(wide, len(missing[key]))
        wide_useful = [c for c in COLORS if ceiling(wide + Counter([c]), len(missing[key])) > wide_base]
        bins.append({'category':category, 'wordnet_lexname':lexnames[category],
                     'noun_token_lengths':[frame[0] for frame in layout], 'exact_layouts':layout,
                     'direct':direct[key], 'weaker_reference':weak[key], 'hue_unverified_names':sorted(missing[key]),
                     'direct_colour_counts':dict(reference), 'direct_pair_ceiling':base,
                     'one_new_independent_name_gains_a_direct_pair_if_colour_in':useful,
                     'optimistic_pair_ceiling':wide_base,
                     'one_new_independent_name_increases_optimistic_ceiling_if_colour_in':wide_useful})
    return bins


def write_gaps(bins):
    save(OUT / 'pair-gaps.json', bins)
    keys = ['WordNet 类别','名长 A/B','直接参照候选','直接对上界','一项即可增加一对的颜色','弱参照候选','缺逐物色票','乐观对上界']
    with (OUT / 'pair-gaps.tsv').open('w', newline='', encoding='utf-8-sig') as stream:
        table = csv.writer(stream, delimiter='\t')
        table.writerow(keys)
        for b in bins:
            table.writerow([b['wordnet_lexname'],'/'.join(map(str, b['noun_token_lengths'])),
                            ' | '.join(f"{r['name']} ({r['colour']})" for r in b['direct']),b['direct_pair_ceiling'],
                            ', '.join(b['one_new_independent_name_gains_a_direct_pair_if_colour_in']),
                            ' | '.join(f"{r['name']} ({r['colour']})" for r in b['weaker_reference']),
                            ' | '.join(b['hue_unverified_names']),b['optimistic_pair_ceiling']])


def appendix():
    path = OUT / 'source-cache' / 'publisher_supplement.docx'
    if file_sha(path) != STASENKO_SHA:
        raise ValueError('Publication attachment mismatch')
    with ZipFile(path) as package:
        root = ET.fromstring(package.read('word/document.xml'))
        attached = sorted(name for name in package.namelist() if name.startswith('word/embeddings/'))
        illustrations = sum(name.startswith('word/media/') and not name.endswith('/') for name in package.namelist())
    w = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    body = root.find(w + 'body')
    table_sizes = [sum(row.tag == w + 'tr' for row in table) for table in body.findall(w + 'tbl')]
    titles = []
    for para in body.findall(w + 'p'):
        title = ' '.join(''.join(node.text or '' for node in para.iter(w + 't')).split())
        if re.match(r'^Table S\s*\d', title) and len(title) < 240:
            label = re.match(r'^Table S\s*\d+', title)
            titles.append(label[0].replace(' ', ''))
    return {'url':STASENKO_URL, 'doi':'10.1016/j.cortex.2014.05.013', 'sha256':STASENKO_SHA,
            'table_sizes_including_headers':table_sizes, 'caption_labels':sorted(set(titles)),
            'embedded_spreadsheets_or_documents':attached, 'illustration_count':illustrations,
            'whole_appendix_table_review':'Supplement gives group or task accuracy/control summaries and examples of the clinical tests. Study II norms are judgments of predetermined true/false propositions and confidence. Illustrations are task examples or clinical charts.',
            'target_norming':'Study IV gave 78 oral-name items to five independent judges. Main-text canonical criterion is at least 3/5; example frog/green. The recovered attachment does not give a 78-item judge-by-hue table, runner-up tally, or full item roster.',
            'target_each_hue_vote_rows':0, 'main_study_example':{'name':'frog','title_hue':'green','runner_up':None,
                                'classification':'published criterion example, not per-item raw counts or independent new family'}}


def finish(center, archive):
    roles = {'questions.jsonl':'questions', 'case_results.json':'case_results', 'conclusion.json':'results',
             'protocol.json':'protocol', 'runtime.log':'log', Path(__file__).name:'script', 'pair-gaps.json':'derived',
             'pair-gaps.tsv':'derived', 'source-review.json':'reproducibility', 'attachment-access.json':'reproducibility',
             'stasenko-appendix.json':'reproducibility', 'centre-search.json':'reproducibility',
             'registration.json':'reproducibility', 'preflight.json':'reproducibility'}
    manifest = OUT / 'archive-files.json'
    save(manifest, {'schema':'research_test_files.v1', 'files':[
        {'path':name, 'role':role, 'retention':'core'} for name, role in roles.items()]})
    path = OUT / 'server-receipt.json'
    note = 'CPU 定向补材，已恢复出版社附档并核实无逐物首色和次色票表，材料门未过。'
    receipt = read(path) if path.exists() else archive.submit(RUN, manifest, 'completed', note)
    if not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified':
        raise ValueError('Archive did not verify')
    readback(center, OUT, RUN, receipt)
    assert_closed(center)
    print('Private readback', receipt['receipt_sha256'], len(receipt['artifacts']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['gaps', 'archive'])
    stage = parser.parse_args().stage
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(center)
    if stage == 'gaps':
        prepare(archive)
        log('Verified archive lineage. Computing exact layout bins and the one-name pairing gain.')
        bins = by_length()
        write_gaps(bins)
        save(OUT / 'stasenko-appendix.json', appendix())
        log(f'Computed {len(bins)} bins and audited the recovered appendix. Targeted source review pending.')
        return

    if not (OUT / 'conclusion.json').exists():
        sources = read(OUT / 'source-review.json')
        if any(r['admitted'] for r in sources):
            raise ValueError('Positive source material requires a separate identity and pair audit before closure')
        bins = read(OUT / 'pair-gaps.json')
        appendix_review = read(OUT / 'stasenko-appendix.json')
        summary = {'approved_gates':GATES, 'shapes_target':24, 'independent_families_target':64,
                   'bins':len(bins), 'direct_candidate_names':sum(len(r['direct']) for r in bins),
                   'direct_pair_upper_bound':sum(r['direct_pair_ceiling'] for r in bins),
                   'optimistic_bound_carried_forward':sum(r['optimistic_pair_ceiling'] for r in bins),
                   'bins_with_direct_gain_from_one_name':sum(bool(r['one_new_independent_name_gains_a_direct_pair_if_colour_in']) for r in bins),
                   'new_post_appendix_source_records':len(sources), 'new_qualified_families':0, 'new_qualified_shape_pairs':0,
                   'stasenko_recovered':True, 'stasenko_usable_item_vote_rows':appendix_review['target_each_hue_vote_rows'],
                   'roster_frozen':False, 'gpu_seconds':0, 'model_forwards':0, 'status':'stopped_at_material_gate'}
        save(OUT / 'case_results.json', {'bins':bins, 'stasenko':appendix_review, 'source_records':sources})
        save(OUT / 'conclusion.json', summary)
        log('Targeted source review finished. Material gate unmet. No forward or GPU allocation.')
        print(summary, flush=True)
    finish(center, archive)


if __name__ == '__main__':
    main()
