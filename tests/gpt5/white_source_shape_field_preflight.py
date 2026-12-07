"""Audit open white inputs and freeze the two-objective native acquisition contract."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from tokenizers import Tokenizer

from green_source_shape_preflight import BASE, MDL, SHAPE, WORD, npz_headers
from green_source_shape_technical import (
    OUT as TECH, CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir,
    digest, file_sha, parent_receipt, read, readback, save, validate_plan, write_questions,
)
from white_source_shape_behavior import OUT as BEHAVIOR


OUT = BASE / 'white_source_shape_field_preflight_v1'
METHOD = 'qwen14-white-source-shape-field-preflight.v1'
RUN = 'qwen14-white-source-shape-field-preflight-v1'
SOURCE = Path(__file__)
SOURCES = {
    BEHAVIOR: ('questions.jsonl', 'case_results.json', 'conclusion.json', 'protocol.json'),
    SHAPE: ('questions.jsonl', 'protocol.json', 'name-field-000.npz'),
    WORD: ('discovery-rows.jsonl', 'protocol.json', 'discovery-fields.npz'),
    TECH: ('color-choices.json', 'protocol.json', 'conclusion.json'),
}
CONTRACT = {
    'width': 96,
    'batch': 16,
    'pilot_gpu_seconds': 240,
    'formal_gpu_seconds': 2400,
    'blocks': list(range(40)),
    'sites': ['last object token', 'actual attribute token', 'last input token'],
    'native_fields': ['G', 'U', 'SiLU(G)*U', 'residual including embedding'],
    'objectives': ['log P(actual first token)', 'logsumexp(white variants) - logsumexp(gray/grey variants)'],
    'attribution': 'Signed A times full-sequence native gradient dF/dA, gathered at the three unchanged token sites.',
    'pilot_gate': 'All 16 exact first token IDs, all 40 blocks and three positions, finite fields and reverse gradients for both objectives; local FP32 B39 finite difference on each objective and row agrees in sign and error <= max(0.20, 0.25*abs(FD)).',
    'formal_gate': 'Pilot pass, measured GPU wall time extrapolated at 1.20 times pilot elapsed times batch count plus start allowance fits 2400s, usable disk and archive capacity, no planned opening of protected cohorts. Preserve all rows and all counterexamples or mark capture incomplete with explicit partial IDs.',
    'sampling': 'Formal 48 x 2 x 4 planned, 46 behavior-qualified families for primary discovery, other rows used as adverse controls. Pilot 16 rows from one qualified and one adverse family, both frames and all arms. Pilot rows are reusable only when tensor identity, code, exact padded geometry and artifact hashes match formal protocol.',
    'shape_scope': 'Keep noncolour generation as observed; truthful shape correctness is missing until an independently checked same-referent reference exists. Shape can check generic answer effects, not certify correct retrieval.',
    'discovery_scope': 'Open discovery only. Freeze community discovery/scoring and matching baseline before reading new attribution arrays; never use archive-open samples for independent confirmation.',
    'resource_estimate': '12,533,760 raw G/U/A + 16,711,680 attribution + 1,259,520 residual bytes per row. About 0.46 GiB pilot and 10.9 GiB formal, before metadata. Main acquisition requires >=16 GiB estimated peak in addition to the project reserve and verified private archive capacity.',
}


def lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def family_ok(rows):
    arms = {(row['frame'], row['arm']): row for row in rows}
    return len(arms) == 8 and all(row['correct'] for row in rows) and all(
        arms[f, 'recall']['tokens'][0] == arms[f, 'copy']['tokens'][0] for f in (0, 1)
    )


def build(archive):
    search = read(OUT/'centre-search.json')
    exact = archive.request(f'/runs?method={METHOD}&limit=1')
    if exact['total']:
        raise ValueError('Use existing preflight registration')
    parents = {folder.name: parent_receipt(archive, folder, names) for folder, names in SOURCES.items()}
    behavior = read(BEHAVIOR/'conclusion.json')
    protocol = read(BEHAVIOR/'protocol.json')
    if not behavior['passed'] or parents[BEHAVIOR.name]['status'] != 'current_center_verified':
        raise ValueError('Verified passing behavior required')
    acquisition = protocol['acquisition']
    if any(read(folder/'protocol.json')['acquisition']['model_snapshot'] != acquisition['model_snapshot'] for folder in SOURCES):
        raise ValueError('Open parents come from different model snapshots')
    tok_path = MDL/'tokenizer.json'
    if file_sha(tok_path) != acquisition['tokenizer_sha256']:
        raise ValueError('The vocabulary differs from the parent acquisition')
    tok = Tokenizer.from_file(str(tok_path))
    colors = read(TECH/'color-choices.json')
    palette = {label: colors[i] for label, i in (('white', 9), ('gray', 3))}
    for label, ids in palette.items():
        actual = {tok.decode([i]).strip().casefold() for i in ids}
        if actual != ({'gray', 'grey'} if label == 'gray' else {'white'}):
            raise ValueError(f'Palette drift for {label}')
    questions = lines(BEHAVIOR/'questions.jsonl')
    scores = {row['case_id']: row for row in read(BEHAVIOR/'case_results.json')}
    groups = defaultdict(list)
    for row in scores.values():
        groups[row['family_id']].append(row)
    qualified = {name for name, group in groups.items() if family_ok(group)}
    if len(questions) != 384 or len(scores) != 384 or set(scores) != {q['case_id'] for q in questions}:
        raise ValueError('White replay dataset drift')
    if len(qualified) != behavior['joint_families'] or len(groups) != 48:
        raise ValueError('Archived gate and case records differ')

    shape_ids = defaultdict(list)
    for row in lines(SHAPE/'questions.jsonl'):
        if row['stage'] != 'diagnostic':
            raise ValueError('Unexpected split in explicitly open diagnostic source')
        shape_ids[tuple(row['input_ids'])].append(row['case_id'])
    word_ids = defaultdict(list)
    for row in lines(WORD/'discovery-rows.jsonl'):
        if row['split'] != 'discovery':
            raise ValueError('Unexpected split in explicitly open word source')
        word_ids[tuple(row['input_ids'])].append(row['case_id'])
    covers = []
    panel = []
    for q in questions:
        row = scores[q['case_id']]
        ids = tuple(q['input_ids'])
        sites = [q['noun_span'][-1], q['attribute_position'], len(ids)-1]
        if not 0 <= sites[0] < sites[1] < sites[2] < CONTRACT['width']:
            raise ValueError(f'Invalid token readout sites for {q["case_id"]}')
        covers.append({'case_id': q['case_id'], 'same_tokens_old_shape': shape_ids[ids],
                       'same_tokens_old_word': word_ids[ids], 'shape_truth': None,
                       'shape_truth_missing_reason': 'No verified same-referent shape label.' if q['arm'] == 'shape' else None})
        panel.append(q | {'original_first': row['tokens'][0], 'archived_output': row['output'],
                          'behavior_qualified_family': q['family_id'] in qualified, 'token_sites': sites})
    adverse = min(set(groups)-qualified, key=lambda name: (-sum(not r['correct'] for r in groups[name]), name))
    positive = min(qualified)
    pilot_ids = [row['case_id'] for row in panel if row['family_id'] in (positive, adverse)]
    if len(pilot_ids) != CONTRACT['batch']:
        raise ValueError('Expected a complete calibration batch')
    inventory = {'parents': parents, 'queries': search['queries'], 'per_case': covers,
                 'open_field_headers': {
                     'shape_name_field': npz_headers(SHAPE/'name-field-000.npz'),
                     'word_discovery': npz_headers(WORD/'discovery-fields.npz'),
                 }}
    frozen = CONTRACT | {'palette': palette, 'pilot_case_ids': pilot_ids, 'panel_sha256': digest(panel),
                         'asset_parents': parents, 'tokenizer_sha256': acquisition['tokenizer_sha256'],
                         'model_snapshot': acquisition['model_snapshot']}

    protocol.update(title='同词白色的全层原场缺件与双归因补采预注册',
                    objective='固定四臂、三个读出位与两种归因目标，核对旧原场复用能力。',
                    principle='逐 token 身份对齐两个已打开原场，再冻结单个技术批和正式采集规则。',
                    hypothesis='白色回忆和抄写有可匹配的行为，但当前存档无法给出同题跨层归因。',
                    alternatives='旧场题面、输出词或部件边界不匹配；形状参照不足；共享显存影响成本。',
                    criteria='保存原场逐题覆盖、缺测、匹配家族和 16 道技术题的可核对合同。')
    code = file_sha(SOURCE)
    protocol['analysis'] = {'method_version': METHOD, 'code_sha256': code,
                            'selection': frozen, 'scoring_sha256': digest(frozen),
                            'required_artifact_roles': ['questions','case_results','results','script','protocol','log','reproducibility']}
    validate_plan(protocol)
    check = archive.preflight(protocol)
    parent_run = parents[BEHAVIOR.name]['run_id']
    if not any(row['run_id'] == parent_run and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('Behavior acquisition lineage was not matched')
    save(OUT/'preflight.json', check)
    reg = archive.start(check, RUN, 'analysis_only', '同题原场查重、覆盖与两种原生归因补采条件，沿用白色开放原题。', parent_run)
    if reg['plan_sha'] != digest(protocol):
        raise ValueError('Center has a different preflight')
    save(OUT/'registration.json', reg)
    save(OUT/'protocol.json', protocol)
    shutil.copyfile(BEHAVIOR/'questions.jsonl', OUT/'questions.jsonl')
    shutil.copyfile(SOURCE, OUT/SOURCE.name)
    save(OUT/'case_results.json', inventory)
    save(OUT/'frozen-contract.json', frozen)
    write_questions(OUT/'candidate-panel.jsonl', panel)
    save(OUT/'conclusion.json', {'open_rows': len(panel), 'qualifying_families': len(qualified),
         'exact_old_shape_matches': sum(bool(row['same_tokens_old_shape']) for row in covers),
         'exact_old_word_matches': sum(bool(row['same_tokens_old_word']) for row in covers),
         'verified_all_layer_two_objective_matches': 0, 'shape_controls_missing_independent_truth': 96,
         'pilot_rows': len(pilot_ids), 'new_gpu_seconds': 0, 'contract_sha256': digest(frozen)})
    (OUT/'runtime.log').write_text('Completed open-only CPU inventory and froze the acquisition contract. No model started.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    checked_dir(OUT, 128*2**20, operation='白色同首词全层归因 CPU 预查')
    archive, center = Client(CENTER, token_file=TOKEN_FILE), Center(CENTER, TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        build(archive)
    roles = {'questions.jsonl':'questions', 'case_results.json':'case_results', 'conclusion.json':'results',
             SOURCE.name:'script', 'protocol.json':'protocol', 'runtime.log':'log'}
    roles.update(dict.fromkeys(('centre-search.json','preflight.json','registration.json','frozen-contract.json','candidate-panel.jsonl'), 'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest, {'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name, role in roles.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(
        RUN, manifest, 'completed', '白色同首词原场身份核对与双归因技术门冻结。')
    readback(center, OUT, RUN, receipt)
    assert_closed(center)
    print(read(OUT/'conclusion.json'), flush=True)
    print('Private readback', receipt['receipt_sha256'], flush=True)


if __name__ == '__main__':
    main()
