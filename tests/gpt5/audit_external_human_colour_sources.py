"""Check public human colour reference candidates without loading model weights."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

from audit_same_colour_holdout_readiness import (
    APPROVED, CENTER, FRAMES, GATES, MODEL, OUT as PREVIOUS, TOKEN_FILE, Center, Client,
    assert_closed, digest, exposure_graph, file_sha, name_key, read, readback, save,
    tokenize, upper_bound, validate_plan,
)
from unaided_colour_memory import CUES


OUT = PREVIOUS.parent / 'same-colour-external-human-sources'
METHOD = 'unaided-same-colour-external-human-sources.v1'
RUN = 'unaided-same-colour-external-human-sources-v1'

# Public appendix identities. These study lists are not a per-hue vote table.
REDMANN_DUTCH = '''potato|strawberry|pineapple|anchor|banana|bear|bomb|bone|butter|bread|bride|cactus|
lemon|rolling pin|pine cone|dolphin|dromedary|hedgehog|egg|acorn|moose|shark|deer|igloo|polar bear|
cheese|camel|kangaroo|cherry|frog|lobster|crocodile|crown|cork|spoon|mammoth|knife|ant|mouse|rhino|
hippopotamus|elephant|pear|peanut|pyramid|shelf|band aid|pumpkin|saxophone|sheep|turtle|screw|
skeleton|snowman|spaghetti|nail|spider|ghost|branch|tooth|tank|tomato|barrel|rope|trumpet|violin|
bat|fly|fork|fire|washing machine|carrot|saddle|sun|swan'''.replace('\n', '').split('|')
REDMANN_GERMAN = '''anvil|ant|pineapple|anchor|branch|bathtub|banana|bee|pear|bomb|bride|dolphin|egg|
acorn|moose|strawberry|peanut|donkey|barrel|fire|fire truck|bat|fly|frog|fox|violin|ghost|shark|
grasshopper|deer|lobster|igloo|kangaroo|cheese|cactus|camel|cherry|bone|nurse|crocodile|lion|corn|
mouth|mother|nail|rhino|hippo|rolling pin|tank|band aid|pyramid|tire|saddle|sheep|turtle|screw|
swan|rope|skeleton|spaghetti|toilet|tomato|walnut|onion'''.replace('\n', '').split('|')

# In Terai's tables these are agreement counts with the author's typical label.
# Participants classified each provided hue independently. No runner-up vote share follows.
TERAI_A = {'strawberry':13, 'bear':13, 'chameleon':13, 'hair':13, 'horse':13, 'leaf':13,
           'tea':12, 'steak':13, 'tomato':13, 'tree':7}
TERAI_B = {'ice cream':12, 'vegetable':12, 'watermelon':8, 'mountain':12, 'traffic light':6,
           'ume':10, 'onion':9, 'ball':11, 'cake':12, 'apple':12, 'lipstick':6,
           'popcorn':12, 'kiwifruit':11, 'cloud':12}

SOURCES = {
    'redmann_dutch': {'url':'https://d-nb.info/1213971640/34#page=156', 'section':'4.2.2, 8.2, Appendix p. 156',
        'public_pdf_sha256':'ad0432f58b4684c562f6ca1ab426026122a1583d20c312b29019fb4acfd7b4d6',
        'measurement':'typical-colour existence on line drawings, up to six ranked hues, weighted rank statistics',
        'qualification':'Stimulus names are present. Public appendix has no identified first-colour and runner-up vote counts per object.'},
    'redmann_german': {'url':'https://d-nb.info/1213971640/34#page=158', 'section':'5.2, 8.2, Appendix p. 158',
        'measurement':'high-diagnosticity stimuli from the German experiment',
        'qualification':'Stimulus names are present. No per-item raw first-choice hue distribution was verified.'},
    'terai_a': {'url':'https://nagoya.repo.nii.ac.jp/record/2005609/files/k14361_thesis.pdf', 'section':'pilot 1, Appendix A pp. 141–142',
        'measurement':'13 respondents classified three provided hues independently by typicality for 10 nouns',
        'qualification':'Agreement with preselected typical colour is available. Other columns give agreement with atypical and unrelated assignments, not runner-up colour votes.'},
    'terai_b': {'url':'https://nagoya.repo.nii.ac.jp/record/2005609/files/k14361_thesis.pdf', 'section':'pilot 2, Appendix B pp. 145–146',
        'measurement':'12 respondents, same task on 14 nouns, Appendix B item names used',
        'qualification':'Multiple hues may be assigned typical by one person. No qualified open-answer vote margin.'},
    'gordon_vollmer': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3014584/', 'section':'Experiment 2, Stimuli',
        'measurement':'15 people, 75 grey photographs, elicited expected colour, means 87.0% (37 diagnostic) and 54.7% (38 others)',
        'qualification':'Group results only in reviewed study. Item identities and per-hue distributions were not verified.'},
    'stasenko': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC4135534/', 'section':'Studies II–IV, supplementary file listed as NIHMS607531-supplement-01.docx',
        'measurement':'oral and picture identification, prototypes evaluated using clinical and control tasks',
        'qualification':'Main results give category-level totals. NCBI returned a browser check for the attachment and Europe PMC did not yield the DOCX. Possible per-item data in the attachment remain unverified.'},
    'cslb': {'url':'https://cslb.psychol.cam.ac.uk/property-norms', 'section':'official resource and collection method in DOI 10.3758/s13428-013-0420-4',
        'measurement':'638 nouns, 30 respondents per noun, produce general properties rather than typical colour answers',
        'qualification':'Property production frequency is a different denominator for colour inference. Dataset owner page requests access by email.'},
    'buchanan': {'url':'https://aquila.usm.edu/student_pubs/13/', 'section':'English Semantic Feature Production Norms',
        'measurement':'4,436 concepts including pooled prior norms and various word classes',
        'qualification':'Feature listing can propose candidates. A non-mention is not a vote for a competing hue.'},
    'snodgrass_update': {'url':'https://link.springer.com/article/10.3758/s13428-026-03069-y', 'section':'Methods and data availability',
        'measurement':'260 objects, 100 participants, three object properties elicited with pictures',
        'qualification':'Use for candidate selection or an explicitly separate picture condition. No open name-only typical-hue counts.'},
    'german_reviewed': {'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10960311/', 'section':'experiment 1 pretest, already audited in Phases 3579–3580',
        'measurement':'German colour patch selection, previously archived spreadsheet',
        'qualification':'Reuse the prior source classification and lookups. This is not a new sample source for the approved gate.'},
    'keha_reviewed': {'url':'https://link.springer.com/article/10.3758/s13428-026-03084-z', 'section':'historical Phase 3581',
        'measurement':'143 nouns, English 11-choice palette, previously audited with source trial counts',
        'qualification':'Already checked in the historical colour-palette analysis. Cue condition differs from open typical-colour responses.'},
}


def log(message):
    now = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
    print(now, message, flush=True)
    with (OUT / 'runtime.log').open('a', encoding='utf-8') as stream:
        print(now, message, file=stream, flush=True)


def prepare(archive):
    search = read(OUT / 'centre-search.json')
    parent = search['material_parent']
    if search['topics'][0]['key'] != 'method' or search['topics'][0]['term'] != METHOD or search['topics'][0]['matches']:
        raise ValueError('Exact no-duplicate query is missing')
    for name, sha in parent['files'].items():
        if file_sha(PREVIOUS / name) != sha:
            raise ValueError(f'Archived material parent changed: {name}')
    local_pdf = OUT / 'source-cache' / 'redmann.pdf'
    if local_pdf.exists() and file_sha(local_pdf) != SOURCES['redmann_dutch']['public_pdf_sha256']:
        raise ValueError('Redmann source PDF differs from the edition audited')
    plan = read(PREVIOUS / 'protocol.json')
    if file_sha(MODEL / 'tokenizer.json') != plan['acquisition']['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from approved snapshot')
    work = {'approved_gates':GATES, 'frames':FRAMES, 'parent':parent,
            'approval_sha256':file_sha(APPROVED), 'sources':SOURCES,
            'scope':'Only public referenced concepts and already audited, unsealed exposure metadata. No GPU, confirmation, lockbox, or outcome access.',
            'source_candidates_are_not_inference_questions':True}
    plan.update(title='无档案颜色 · 新公开人类典型色来源与同类等长形状配对容量',
                objective='追查能否补齐获批方案所需的新家族与形状对照',
                criteria='按原人类典型色票门，再查历史家族及同 WordNet 类、同读出位置稀缺性。未到 64 家族及 24 对停止。')
    plan['analysis'].update(method_version=METHOD, code_sha256=file_sha(Path(__file__)),
                            scoring_sha256=digest(work), selection=work)
    validate_plan(plan)
    save(OUT / 'protocol.json', plan)
    save(OUT / 'sources.json', SOURCES)
    shutil.copyfile(Path(__file__), OUT / Path(__file__).name)
    shutil.copyfile(PREVIOUS / 'questions.jsonl', OUT / 'questions.jsonl')
    preflight = archive.preflight(plan)
    if not any(r['run_id'] == parent['run_id'] and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Cannot verify the previous acquisition lineage')
    save(OUT / 'preflight.json', preflight)
    registration = archive.start(preflight, RUN, 'analysis_only',
        '复用已归档材料审计，仅核对新公开人类典型色证据并估计同类、等长、异色物对，未采集模型数据。', parent['run_id'])
    if registration['plan_sha'] != digest(plan):
        raise ValueError('Registered experiment differs')
    save(OUT / 'registration.json', registration)


def source_items():
    if len(REDMANN_DUTCH) != 75 or len(REDMANN_GERMAN) != 64 or len(TERAI_A) + len(TERAI_B) != 24:
        raise ValueError('Incomplete appendix transcription')
    for key, names in [('redmann_dutch', REDMANN_DUTCH), ('redmann_german', REDMANN_GERMAN)]:
        for index, name in enumerate(names, 1):
            yield key, index, name, None
    for key, counts, total in [('terai_a', TERAI_A, 13), ('terai_b', TERAI_B, 12)]:
        for index, (name, count) in enumerate(counts.items(), 1):
            yield key, index, name, {'author_label_confirmations':count, 'raters':total}


def screen():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    nouns, inflections, attributes, old, old_senses, old_parents, old_tails = exposure_graph()
    previous = read(PREVIOUS / 'case_results.json')
    audited = {r['name'] for r in previous}
    rows = []
    for source, index, literal, numbers in source_items():
        name = name_key({'hippo':'hippopotamus', 'kiwifruit':'kiwi fruit'}.get(literal, literal))
        key, head = name.replace(' ', '_'), name.split()[-1]
        sense = nouns.get(key) or next((nouns[lemma] for lemma in inflections.get(key, ()) if lemma in nouns), None)
        category, parents = attributes.get(sense, (None, []))
        screening = []
        if name in old or any(name_key(lemma) in old for lemma in inflections.get(key, ())):
            screening.append('historical_literal_or_inflection')
        if sense in old_senses:
            screening.append('historical_wordnet_sense')
        if set(parents) & old_parents or {head, *inflections.get(head, ())} & old_tails:
            screening.append('historical_parent_or_head_family')
        if category is None:
            screening.append('unverified_wordnet_category')
        if any(cue in name for cue in CUES if len(cue) >= 4):
            screening.append('name_has_colour_cue')
        layout = tokenize(tokenizer, name) if not screening else None
        if not screening and layout is None:
            screening.append('readout_alignment_failed')
        reasons = ['per_item_hue_votes_missing' if numbers is None else 'runner_up_hue_votes_unavailable_from_rating_task']
        if numbers is not None and numbers['author_label_confirmations'] * 5 < numbers['raters'] * 3:
            reasons.append('author_label_agreement_below_60_percent_even_in_cued_task')
        rows.append({'source':source, 'source_row':index, 'source_name':literal, 'name':name, 'numbers':numbers,
                     'category':category, 'sense':sense, 'family_head':head, 'family_parents':parents,
                     'already_in_previous_source_audit':name in audited,
                     'candidate_layout':layout, 'screening_exclusions':screening, 'reference_exclusions':reasons,
                     'verified_expected_hue':None, 'admitted':False})
    return rows, previous, len(old)


def summarize(rows, previous, exposure_count):
    direct = [r for r in previous if not r['exclusions'] and r['mode'] == 'direct_reference']
    optimistic_old = [r for r in previous if not r['exclusions']]
    assignable = {r['name']:r for r in rows if not r['screening_exclusions'] and not r['already_in_previous_source_audit']}
    # More generous than actual matching: ignore family overlap and let each pending item have any hue.
    # For n items and at least m of one known hue, disjoint different-hue pairs cannot exceed either bound.
    buckets = {}
    for r in optimistic_old:
        bucket = (r['category'], tuple(map(tuple, r['positions'])))
        buckets.setdefault(bucket, Counter()).update(r['colours'])
    for r in assignable.values():
        bucket = (r['category'], tuple(map(tuple, r['candidate_layout'])))
        buckets.setdefault(bucket, Counter()).update([None])
    ceiling = 0
    for counts in buckets.values():
        n = counts.total()
        largest_fixed = max((v for k, v in counts.items() if k is not None), default=0)
        ceiling += min(n // 2, n - largest_fixed)
    return {'material_gates':GATES, 'public_source_records_reviewed':len(SOURCES),
            'appendix_rows_screened':len(rows), 'unique_normalized_names':len({r['name'] for r in rows}),
            'new_source_name_distinct_and_token_eligible_even_if_hue_assumed':len(assignable),
            'rows_by_source':dict(Counter(r['source'] for r in rows)),
            'exposed_names_from_previous_graph':exposure_count,
            'screening_exclusion_counts_rows_multi':dict(Counter(reason for r in rows for reason in r['screening_exclusions'])),
            'reference_exclusion_counts_rows_multi':dict(Counter(reason for r in rows for reason in r['reference_exclusions'])),
            'new_families_admitted':0, 'new_disjoint_shape_pairs_admitted':0,
            'previous_direct_candidates_before_final_family_check':len(direct),
            'previous_direct_shape_pair_upper_bound':upper_bound(direct),
            'previous_plus_pending_name_capacity_upper_bound':len(optimistic_old) + len(assignable),
            'previous_plus_pending_shape_pair_ceiling':ceiling,
            'ceiling_scope':'Only itemized sources screened here and prior Phase 3621 candidates. Pending hues are unconstrained and distinct name counts ignore shared families.',
            'roster_frozen':False, 'execution_status':'stopped_at_material_gate', 'model_forwards':0, 'gpu_seconds':0,
            'experiment_technical_behavior_prediction_and_intervention_gates_evaluated':False}


def finish(archive, center):
    roles = {'questions.jsonl':'questions', 'case_results.json':'case_results', 'conclusion.json':'results',
             'protocol.json':'protocol', 'runtime.log':'log', Path(__file__).name:'script',
             'centre-search.json':'reproducibility', 'sources.json':'reproducibility',
             'preflight.json':'reproducibility', 'registration.json':'reproducibility'}
    receipt_path = OUT / 'server-receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
    else:
        manifest = OUT / 'archive-files.json'
        save(manifest, {'schema':'research_test_files.v1', 'files':[
            {'path':name, 'role':role, 'retention':'core'} for name, role in roles.items()]})
        receipt = archive.submit(RUN, manifest, 'completed', 'CPU 材料审计完成，正式实验因未过材料门而未启动。')
    if receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']:
        raise ValueError('Private receipt not verified')
    readback(center, OUT, RUN, receipt)
    assert_closed(center)
    print('Private readback', receipt['receipt_sha256'], len(receipt['artifacts']), flush=True)


def main():
    began = time.monotonic()
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(center)
    if (OUT / 'readback.json').exists():
        return
    if (OUT / 'conclusion.json').exists():
        finish(archive, center)
        return
    if not (OUT / 'registration.json').exists():
        prepare(archive)
    log('Audit public source references and both prompt layouts, 0/163 item rows; CPU only, ETA under one minute.')
    rows, previous, exposure_count = screen()
    result = summarize(rows, previous, exposure_count)
    save(OUT / 'case_results.json', rows)
    log(f'Checked {len(rows)}/{len(rows)} item rows after {time.monotonic() - began:.1f}s; ETA 0 for local screening, then archive.')
    save(OUT / 'conclusion.json', result)
    print(result, flush=True)
    finish(archive, center)


if __name__ == '__main__':
    main()
