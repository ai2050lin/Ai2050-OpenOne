"""Compile a private v2 record from a separately registered native capture."""

import argparse
import math
import re
from pathlib import Path

from prepare_fleet_work_unit_approval import OUT, checked_dir, read, save, sha
from deploy.fleet_checker import SCHEMA_PRIVATE, spearman, validate_lockbox
from shared.dist_protocol.test_archive import digest, validate_plan


def compile_record(intake, items_file, capture_file, run, prereg_file):
    plan, final, receipt = (run[key] for key in ('plan', 'final', 'receipt'))
    prereg = read(prereg_file)
    validate_plan(plan)
    selection = plan['analysis']['selection']
    provenance = {'input_sha256': sha(items_file), 'prereg_sha256': sha(prereg_file), 'unit': intake['unit']}
    if (run['state'] != 'completed' or receipt['archive_state'] != 'server_verified' or receipt['missing_core_roles']
            or receipt['run_id'] != run['id'] or receipt['plan_sha256'] != digest(plan)
            or receipt['manifest_sha256'] != digest(final)
            or receipt['receipt_sha256'] != digest({k:v for k,v in receipt.items() if k != 'receipt_sha256'})):
        raise ValueError('需要带原始正式回执的完整已归档运行详情')
    if (intake['material_file_sha256'] != provenance['input_sha256']
            or any(selection.get(key) != value for key,value in provenance.items())
            or selection.get('scope') != 'private-lockbox-native-v2'
            or plan['acquisition']['model_snapshot'] != intake['model_snapshot']
            or plan['acquisition']['tokenizer_sha256'] != intake['tokenizer_sha256']
            or plan['acquisition']['precision'] != 'bf16'):
        raise ValueError('正式计划没有绑定该锁箱、模型快照、原生目标及冻结规则')
    if intake['unit'] == 'native_expected_colour_margin':
        reference_sha = prereg.get('private_colour_references_sha256', '')
        if (re.fullmatch(r'[a-f0-9]{64}', reference_sha) is None
                or reference_sha != intake.get('private_colour_references_sha256', reference_sha)
                or not any(
                a['name'] == 'private-colour-references.json' and a['sha256'] == reference_sha
                and a['availability'] == 'uploaded' for a in receipt['artifacts'])):
            raise ValueError('无档案颜色目标需要独立羽色依据和正式回执')
    checks = prereg['exposure_audit']
    if (checks.get('status') != 'reviewed' or not checks.get('reviewer')
            or not re.fullmatch(r'[a-f0-9]{64}', checks.get('center_history_sha256', ''))
            or checks.get('materials_audit_sha256') != intake.get('materials_audit_sha256')):
        raise ValueError('需先完成题族、句式与别名曝光审计')
    if not any(a['name'] == 'native-lockbox-capture.json' and a['role'] == 'native_field'
               and a['availability'] == 'uploaded' and a['sha256'] == sha(capture_file)
               and a['size'] == capture_file.stat().st_size for a in receipt['artifacts']):
        raise ValueError('锁箱不能使用未归档的真值摘录')

    capture, frozen = read(capture_file), read(items_file)
    if (capture.get('schema') != 'fleet_native_lockbox_capture.v1' or capture.get('run_id') != run['id']
            or capture.get('model_snapshot') != intake['model_snapshot']
            or capture.get('tokenizer_sha256') != intake['tokenizer_sha256'] or capture.get('unit') != intake['unit']):
        raise ValueError('原生采集成果的身份不一致')
    observed = {row['item_id']: row for row in capture['rows']}
    if (len(frozen) != 48 or len({row['family_id'] for row in frozen}) != len(frozen)
            or len(observed) != len(capture['rows']) or set(observed) != {row['item_id'] for row in frozen}):
        raise ValueError('锁箱必须完整覆盖冻结的独立家族，每题恰有一次观测')
    sources, baseline_names = prereg['feature_sources'], prereg['baseline_names']
    if (not sources or any(src != intake['feature_candidates'].get(k) for k,src in sources.items())
            or not baseline_names or len(set(baseline_names)) != len(baseline_names)):
        raise ValueError('输入特征、基线须先冻结')
    items, truth = [], {}
    baseline_predictions = {name:[] for name in baseline_names}
    for item in frozen:
        key = item['item_id']
        row = observed[key]
        if row.get('gate_passed') is not True or row['text_sha256'] != digest(item['text']):
            raise ValueError('锁箱原题身份或原生读数门失败')
        if row['baselines'].keys() != baseline_predictions.keys():
            raise ValueError('基线逐题产物不完整')
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in [*row['baselines'].values(), row['truth']]):
            raise ValueError('真值和对照须为有限实测或预注册预测值')
        for label, vector in baseline_predictions.items():
            vector.append(row['baselines'][label])
        truth[key] = row['truth']
        items.append({'item_id':key,'family_id':item['family_id'],'text':item['text'],'features':row['features']})
    values = list(truth.values())
    if spearman(values, values) is None:
        raise ValueError('原生真值没有可判别的排序变化')
    baselines = {}
    for name, predictions in baseline_predictions.items():
        score = spearman(predictions, values)
        if score is None and name != 'constant':
            raise ValueError('冻结基线发生退化，须保留失败并暂停验收')
        baselines[name] = 0. if score is None else score
    record = {'schema':SCHEMA_PRIVATE,'heldout_set':prereg['heldout_set'],'model':'Qwen3-14B','unit':intake['unit'],
              'method':'rank','readout_layer':intake['readout_layer'],'feature_sources':sources,
              'items':items,'truth':truth,'discovery_families':checks['exposed_family_ids'],
              'pass_rule':prereg['pass_rule'],'baselines':baselines,
              'max_submissions':intake['max_submissions'],'max_per_node':intake['max_per_node']}
    errors = validate_lockbox(record)
    if errors:
        raise ValueError('; '.join(errors))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=('goodfire', 'colour-memory'))
    parser.add_argument('--run-detail', required=True, type=Path)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--prereg', required=True, type=Path)
    parser.add_argument('--revision', choices=('v1', 'v3'), default='v1')
    args = parser.parse_args()
    private = OUT/('lockbox-revision-v3' if args.revision=='v3' else 'private-lockbox-inputs')
    record = compile_record(read(private/(args.lane+'.intake.json')), private/(args.lane+'.items.json'),
                            args.capture, read(args.run_detail), args.prereg)
    output = checked_dir(private, 8_000_000, operation='私有 v2 锁箱编译')
    path = output/(args.lane+'.heldout.v2.json')
    if path.exists():
        raise FileExistsError('现有私有锁箱不可覆盖')
    save(path, record)
    print(f'{args.lane}: 通过本地 v2 校验，{len(record["items"])} 个家族，未提交中心。',flush=True)


if __name__ == '__main__':
    main()
