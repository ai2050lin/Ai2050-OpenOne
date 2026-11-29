# -*- coding: utf-8 -*-
"""fleet_checker —— 研究集群参与层的检验器（中心不跑 GPU，只做机器可判的部分）。

两层检验的分工见 deploy/README_FLEET.md：

* 事实层：已有的上传校验、漂移断言、双节点复算（distributed_service / census_service），这里只做只读汇总；
* 解释层：没有「编译器」，只能证伪。每条解释必须附带对一份冻结留出集的预测，
  检验器把预测与真实激活比对，并与两个基线比较（随机方向、同层邻居）。

只依赖标准库，可被中心服务、节点与测试单独导入。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_INTERPRETATION = 'interpretation_test.v1'
SCHEMA_HELDOUT = 'heldout_set.v1'
SCHEMA_REFUTATION = 'refutation.v1'
SCHEMA_PRIVATE = 'heldout_set.v2'
SCHEMA_EXECUTABLE = 'interpretation_test.v2'
METHODS = ('detect', 'rank')
OPS = ('>=', '<=', '>', '<', '==', '!=')

DEFAULT_PASS_RULE = {'min_score': 0.70, 'margin': 0.05, 'min_coverage': 0.90}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def content_id(prefix: str, value: Any) -> str:
    return prefix + hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()[:20]


# ---------- 指标 ----------

def _ranks(values: Sequence[float]) -> List[float]:
    """平均秩（并列取平均）。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def auc(pairs: Sequence[Tuple[float, bool]]) -> Optional[float]:
    """秩式 AUC（Mann-Whitney，并列记 0.5）。正类或负类为空时返回 None。"""
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    ranks = _ranks([s for s, _ in pairs])
    n_pos, n_neg = len(pos), len(neg)
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(list(xs)), _ranks(list(ys))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if vx == 0.0 or vy == 0.0:
        return None
    return cov / (vx * vy)


# ---------- 留出集 ----------

def validate_heldout(record: Dict[str, Any]) -> List[str]:
    """heldout_set.v1：公开部分与真值分开保存，对外只下发公开部分。"""
    errors: List[str] = []
    if record.get('schema') != SCHEMA_HELDOUT:
        errors.append(f'schema 必须是 {SCHEMA_HELDOUT}')
    for key in ('heldout_set', 'model', 'unit', 'method', 'items', 'truth'):
        if key not in record:
            errors.append(f'缺少字段 {key}')
    if errors:
        return errors
    if not isinstance(record['heldout_set'], str) or not record['heldout_set']:
        errors.append('heldout_set 必须是非空字符串')
    if record.get('method') not in METHODS:
        errors.append(f'method 必须是 {METHODS}')
    items, truth = record.get('items'), record.get('truth')
    if not isinstance(items, list) or len(items) < 8:
        errors.append('items 至少 8 条')
        items = items if isinstance(items, list) else []
    if not isinstance(truth, dict):
        errors.append('truth 必须是对象 {item_id: label 或 activation}')
        truth = {}
    ids = [it.get('item_id') for it in items if isinstance(it, dict)]
    if len(ids) != len(items) or len(set(ids)) != len(ids):
        errors.append('items 的 item_id 缺失或重复')
    if set(ids) != set(truth.keys()):
        errors.append('truth 的键必须与 items 的 item_id 一一对应')
    if record.get('method') == 'detect':
        labels = [v for v in truth.values()]
        if not all(isinstance(v, bool) for v in labels):
            errors.append('detect 方法的 truth 取值必须是布尔')
        elif not any(labels) or all(labels):
            errors.append('detect 方法需要正负例都有')
    else:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in truth.values()):
            errors.append('rank 方法的 truth 取值必须是数值')
    baselines = record.get('baselines')
    if not isinstance(baselines, dict) or not baselines:
        errors.append('baselines 必须至少给出一个基线分数（如 random_direction、neighbor）')
    else:
        for name, value in baselines.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                errors.append(f'基线 {name} 的分数必须是有限数值')
    rule = record.get('pass_rule', DEFAULT_PASS_RULE)
    if not isinstance(rule, dict):
        errors.append('pass_rule 必须是对象')
    return errors


def heldout_public(record: Dict[str, Any]) -> Dict[str, Any]:
    """给参与者看的留出集：不含真值。基线分数与通过门槛公开，方便自查。"""
    return {
        'schema': SCHEMA_HELDOUT, 'heldout_set': record['heldout_set'],
        'model': record.get('model'), 'unit': record.get('unit'), 'method': record.get('method'),
        'baselines': record.get('baselines'), 'pass_rule': record.get('pass_rule', DEFAULT_PASS_RULE),
        'n_items': len(record.get('items') or []),
        'items': [{'item_id': it.get('item_id'), 'text': it.get('text', '')}
                  for it in (record.get('items') or []) if isinstance(it, dict)],
    }


def validate_lockbox(record: dict) -> List[str]:
    """Private rows accept only contract-declared, precomputed input features."""
    if record.get('schema') != SCHEMA_PRIVATE:
        return ['使用 heldout_set.v2 登记私有锁箱']
    errors = validate_heldout(dict(record, schema=SCHEMA_HELDOUT))
    if errors:
        return errors
    items = record['items']
    if len(items) > 10000 or len(canonical_json(record)) > 8_000_000:
        return ['锁箱超过大小上限']
    sources = record.get('feature_sources', {})
    if not isinstance(sources, dict) or len(sources) > 128 or any(
            not isinstance(name, str) or not 0 < len(name) <= 80 or not isinstance(source, dict)
            or set(source) - {'kind', 'layer'} or source.get('kind') not in ('text', 'upstream')
            for name, source in sources.items()):
        return ['feature_sources 必须声明文本或上游特征']
    readout = record.get('readout_layer')
    if type(readout) is not int or readout < 0 or any(
            (source['kind'] == 'text' and 'layer' in source) or
            (source['kind'] == 'upstream' and (type(source.get('layer')) is not int
             or not 0 <= source['layer'] < readout)) for source in sources.values()):
        return ['上游特征必须严格早于目标层']
    for row in items:
        features = row.get('features', {})
        if (not isinstance(row.get('text'), str) or not row['text'].strip() or len(row['text']) > 24000
                or not isinstance(row.get('family_id'), str) or not row['family_id'].strip()
                or not isinstance(features, dict) or features.keys() != sources.keys()
                or any(not _bounded_number(value) for value in features.values())):
            return ['每条锁箱材料须有题面、家族及完整有限的预注册特征']
    if record['method'] == 'detect':
        families = {}
        for row in items:
            label = record['truth'][row['item_id']]
            if families.setdefault(row['family_id'], label) != label:
                return ['detect 家族内目标应一致，成对条件改用预注册差分记录']
    exposures = record.get('discovery_families')
    if (not isinstance(exposures, list) or not exposures or
            any(not isinstance(v, str) or not v.strip() for v in exposures) or
            set(exposures) & {row['family_id'] for row in items}):
        return ['锁箱家族必须与登记的发现家族无重叠']
    if record['method'] == 'rank' and any(not _bounded_number(v) for v in record['truth'].values()):
        return ['rank 真值必须是有限数值']
    rule = record.get('pass_rule', {})
    if (set(rule) != {'min_coverage', 'min_score', 'margin'} or rule['min_coverage'] != 1
            or not all(_bounded_number(v) for v in rule.values())
            or not (-1.0 <= rule['min_score'] <= 1 and 0 <= rule['margin'] <= 1)):
        return ['锁箱须预注册完整覆盖、最低分和基线提升']
    if not all(-1 <= value <= 1 for value in record['baselines'].values()):
        return ['锁箱基线分数超出范围']
    for key, ceiling in (('max_submissions', 20), ('max_per_node', 5)):
        if type(record.get(key)) is not int or not 1 <= record[key] <= ceiling:
            return [f'{key} 超出评估预算范围']
    return []


def _bounded_number(value: Any) -> bool:
    return type(value) in (int, float) and -1e9 <= value <= 1e9


def validate_program(program: dict, heldout: dict) -> None:
    if not isinstance(program, dict):
        raise ValueError('program 必须是白名单规则或线性探针')
    kind = program.get('kind')
    if kind == 'text_contains' and set(program) == {'kind', 'terms'}:
        terms = program['terms']
        if isinstance(terms, list) and 1 <= len(terms) <= 8 and all(
                isinstance(term, str) and 1 <= len(term) <= 80 and term.strip() == term for term in terms):
            return
    if kind == 'linear' and set(program) == {'kind', 'weights', 'bias'}:
        weights = program['weights']
        if (isinstance(weights, dict) and 1 <= len(weights) <= 32
                and set(weights) <= set(heldout['feature_sources'])
                and _bounded_number(program['bias']) and all(_bounded_number(v) for v in weights.values())):
            return
    raise ValueError('program 使用了未允许的输入、指令或维度')


def score_program(program: dict, heldout: dict) -> dict:
    """Invoke only the declared transform. Every family contributes one observation."""
    from statistics import fmean

    families: Dict[str, list] = {}
    for row in heldout['items']:
        if program['kind'] == 'text_contains':
            text = row['text'].casefold()
            score = sum(term.casefold() in text for term in program['terms'])
        else:
            score = program['bias'] + math.fsum(weight * row['features'][key]
                                                for key, weight in sorted(program['weights'].items()))
        families.setdefault(row['family_id'], []).append((score, heldout['truth'][row['item_id']]))
    method = heldout['method']
    if method == 'detect':
        for pairs in families.values():
            if len({target for _, target in pairs}) != 1:
                raise ValueError('detect 家族内目标应一致，成对条件改用预注册差分记录')
        score = auc([(fmean(value for value, _ in pairs), pairs[0][1]) for pairs in families.values()])
        metric = 'auc'
    else:
        score = spearman([fmean(v for v, _ in pairs) for pairs in families.values()],
                         [fmean(v for _, v in pairs) for pairs in families.values()])
        metric = 'spearman'
    rule = heldout['pass_rule']
    threshold = max(rule['min_score'], max(heldout['baselines'].values()) + rule['margin'])
    return {'metric': metric, 'score': score, 'threshold': threshold, 'n_families': len(families),
            'coverage': 1.0, 'passed': score is not None and score >= threshold}


# ---------- 解释检验 ----------

def _dig(data: Any, path: str) -> Tuple[bool, Any]:
    """按点路径取值：result.metrics.auc。缺失返回 (False, None)。"""
    cur = data
    for part in path.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def score_interpretation(test: Dict[str, Any], heldout: Dict[str, Any]) -> Dict[str, Any]:
    """对一份解释做留出预测检验。返回值全部可序列化。

    test（interpretation_test.v1）:
        schema, heldout_set, explanation, predictions[{item_id, score, predicted_active?}], threshold?

    通过条件（预注册在留出集的 pass_rule）:
        覆盖率 >= min_coverage，且 score >= max(min_score, max(基线) + margin)。
    未预测的条目在 detect 方法中按最低分处理（不能靠不预测蒙混）。
    """
    out: Dict[str, Any] = {'schema': SCHEMA_INTERPRETATION, 'heldout_set': test.get('heldout_set'),
                           'errors': [], 'passed': False, 'score': None, 'threshold': None,
                           'baselines': {}, 'coverage': 0.0, 'n_items': 0, 'n_predicted': 0}
    if test.get('schema') != SCHEMA_INTERPRETATION:
        out['errors'].append(f'schema 必须是 {SCHEMA_INTERPRETATION}')
    if test.get('heldout_set') != heldout.get('heldout_set'):
        out['errors'].append('heldout_set 与留出集不一致')
    explanation = test.get('explanation')
    if not isinstance(explanation, str) or not explanation.strip():
        out['errors'].append('explanation 必须是非空文本')
    predictions = test.get('predictions')
    if not isinstance(predictions, list) or not predictions:
        out['errors'].append('predictions 必须是非空列表')
        predictions = []
    scores: Dict[str, float] = {}
    for p in predictions:
        if not isinstance(p, dict) or not isinstance(p.get('item_id'), str):
            out['errors'].append('prediction 需要 item_id')
            continue
        value = p.get('score')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            out['errors'].append(f'预测 {p["item_id"]} 的 score 必须是有限数值')
            continue
        scores[p['item_id']] = float(value)
    if out['errors']:
        return out

    truth = heldout.get('truth') or {}
    item_ids = [it.get('item_id') for it in (heldout.get('items') or [])]
    method = heldout.get('method')
    rule = heldout.get('pass_rule') or DEFAULT_PASS_RULE
    min_score = float(rule.get('min_score', DEFAULT_PASS_RULE['min_score']))
    margin = float(rule.get('margin', DEFAULT_PASS_RULE['margin']))
    min_coverage = float(rule.get('min_coverage', DEFAULT_PASS_RULE['min_coverage']))
    baselines = {k: float(v) for k, v in (heldout.get('baselines') or {}).items()}
    unknown = sorted(set(scores) - set(item_ids))
    if unknown:
        out['errors'].append(f'预测了不属于留出集的条目：{unknown[:5]}')
        return out

    out['n_items'] = len(item_ids)
    out['n_predicted'] = sum(1 for i in item_ids if i in scores)
    out['coverage'] = round(out['n_predicted'] / len(item_ids), 6) if item_ids else 0.0
    out['baselines'] = baselines
    if method == 'detect':
        missing = min(scores.values()) - 1.0 if scores else 0.0
        pairs = [(scores.get(i, missing), bool(truth.get(i))) for i in item_ids if i in truth]
        out['score'] = auc(pairs)
        out['metric'] = 'auc'
    else:
        xs = [scores[i] for i in item_ids if i in scores and i in truth]
        ys = [float(truth[i]) for i in item_ids if i in scores and i in truth]
        out['score'] = spearman(xs, ys)
        out['metric'] = 'spearman'
    score = out['score']
    if score is None:
        out['errors'].append('样本不足以计算分数')
        return out
    out['score'] = round(score, 6)
    out['threshold'] = round(max([min_score] + [b + margin for b in baselines.values()]), 6)
    out['margin_over_baseline'] = round(score - max(baselines.values()), 6) if baselines else None
    out['passed'] = bool(out['coverage'] >= min_coverage and score >= out['threshold'])
    out['fail_reasons'] = []
    if out['coverage'] < min_coverage:
        out['fail_reasons'].append(f'覆盖率 {out["coverage"]:.2f} < {min_coverage:.2f}')
    if score < out['threshold']:
        out['fail_reasons'].append(f'{out["metric"]} {score:.3f} < 门槛 {out["threshold"]:.3f}')
    return out


# ---------- 反例与合同规则 ----------

def validate_refutation(refutation: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if refutation.get('schema') != SCHEMA_REFUTATION:
        errors.append(f'schema 必须是 {SCHEMA_REFUTATION}')
    for key in ('target_claim', 'counterexample', 'evidence'):
        value = refutation.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'{key} 必须是非空文本')
    return errors


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def evaluate_rule(rule: Optional[Dict[str, Any]], result: Dict[str, Any]) -> Dict[str, Any]:
    """预注册规则的机械判定：{"path": "metrics.auc", "op": ">=", "value": 0.7}。

    返回 verdict: passed / failed / inconclusive（取不到值时不猜）。
    """
    if not rule:
        return {'verdict': 'inconclusive', 'reason': '合同没有机器规则，等待人工审阅'}
    path, op, expected = rule.get('path'), rule.get('op'), _as_number(rule.get('value'))
    if not isinstance(path, str) or op not in OPS or expected is None:
        return {'verdict': 'inconclusive', 'reason': '合同规则格式不合法'}
    found, raw = _dig(result, path)
    actual = _as_number(raw)
    if not found or actual is None:
        return {'verdict': 'inconclusive', 'reason': f'结果里没有可比较的数值 {path}'}
    ok = {'>=': actual >= expected, '<=': actual <= expected, '>': actual > expected,
          '<': actual < expected, '==': actual == expected, '!=': actual != expected}[op]
    return {'verdict': 'passed' if ok else 'failed', 'path': path, 'op': op,
            'expected': expected, 'actual': actual}


def fact_layer_summary(result_row: Optional[Dict[str, Any]], audit_row: Optional[Dict[str, Any]],
                       replicas: int) -> Dict[str, Any]:
    """事实层只读汇总：只说明产物可信、可以合并，不是证据晋级。"""
    summary: Dict[str, Any] = {'result_present': result_row is not None, 'replicas': replicas,
                               'audit_status': (audit_row or {}).get('status', 'pending'),
                               'note': '事实层只说明产物可信、可以合并，不是证据晋级'}
    if result_row is not None:
        summary['design_sha'] = result_row.get('design_sha')
        summary['model_id'] = result_row.get('model_id')
        summary['model_rev'] = result_row.get('model_rev')
        summary['kind'] = result_row.get('kind')
    if audit_row is not None:
        try:
            checks = json.loads(audit_row.get('checks_json') or '[]')
        except (TypeError, ValueError):
            checks = []
        summary['checks'] = [{'name': c.get('name'), 'status': c.get('status')}
                             for c in checks if isinstance(c, dict)]
    return summary
