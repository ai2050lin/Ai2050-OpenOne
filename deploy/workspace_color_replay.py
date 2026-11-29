"""Read an archived long-color-binding pair without running the model."""

import base64
from collections import Counter
from functools import lru_cache
import json
from zipfile import ZipFile

import numpy as np

from shared.dist_protocol.test_archive import file_sha


def receipt_object(backing, receipt, role, name, limit):
    availability = 'local_verified' if receipt.get('schema')=='local_pending_manifest.v1' else 'uploaded'
    item = next((item for item in receipt['artifacts']
                 if item['role'] == role and item['name'] == name
                 and item['availability'] == availability), None)
    if item is None or not 0 < item['size'] <= limit:
        raise FileNotFoundError('同题原场或复核材料尚未随归档提供')
    path = backing.download(item['sha256'])
    stat = path.stat()
    if stat.st_size != item['size'] or verified_hash(path, stat.st_mtime_ns, stat.st_size) != item['sha256']:
        raise ValueError('同题产物与归档回执不符')
    return path, item['sha256']


@lru_cache(maxsize=16)
def verified_hash(path, modified, size):
    return file_sha(path)


@lru_cache(maxsize=24)
def load_rows(path, case_ids):
    with path.open(encoding='utf-8') as stream:
        rows = {}
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('case_id') in case_ids:
                if row['case_id'] in rows:
                    raise ValueError('归档原题 ID 重复')
                rows[row['case_id']] = row
    if rows.keys() != set(case_ids):
        raise FileNotFoundError('归档缺少绑定对照的原题')
    return [rows[key] for key in case_ids]


@lru_cache(maxsize=4)
def native_arm(path, sha, case_id, layers, heads, kv, channels, hidden, ffn):
    shapes = {
        'head_z': (layers, heads, channels), 'head_q': (layers, heads, channels),
        'head_k': (layers, 2, kv, channels), 'head_v': (layers, 2, kv, channels),
        'gate': (layers, ffn), 'up': (layers, ffn), 'activation': (layers, ffn),
        'head_mass': (layers, heads, 2), 'hs': (layers, 3, hidden),
    }
    return case_arrays(path, case_id, {name:(shape,'<f4' if name=='head_mass' else '<u2')
                                       for name,shape in shapes.items()}, 96)


@lru_cache(maxsize=4)
def attributed_arm(path, sha, case_id, heads, channels, ffn):
    return case_arrays(path, case_id, {f'{module}_{kind}':(shape,'<f4')
                      for module,shape in (('head',(heads,channels)), ('mlp',(ffn,)))
                      for kind in ('activation','gradient')}, 128)


def case_arrays(path, case_id, fields, limit):
    data = {}
    with ZipFile(path) as packed:
        members = packed.namelist()
        if len(members) != len(set(members)) or packed.getinfo('case_ids.npy').file_size > 2**16:
            raise ValueError('原场分片存在重复字段或索引超限')
        with packed.open('case_ids.npy') as stream:
            ids = np.lib.format.read_array(stream, allow_pickle=False)
        matches = np.flatnonzero(ids == case_id)
        if ids.ndim != 1 or not 1 <= len(ids) <= limit or len(matches) != 1:
            raise ValueError('分片中无法唯一定位原题')
        idx = matches[0]
        for field, (shape, expected) in fields.items():
            with packed.open(field + '.npy') as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError('不支持的原场字节格式')
                stored, transposed, dtype = np.lib.format.read_array_header_1_0(stream)
                if stored != (len(ids), *shape) or transposed or dtype.str != expected:
                    raise ValueError('颜色原场的轴或精度与快照不符')
                stride = int(np.prod(shape)) * dtype.itemsize
                if stream.tell() + stride * len(ids) != packed.getinfo(field + '.npy').file_size:
                    raise ValueError('原场字段长度与声明的轴不符')
                stream.seek(stride * idx, 1)
                data[field] = np.frombuffer(stream.read(stride), dtype=dtype).reshape(shape)
    return data


def encode(bits, dtype='<u2'):
    return base64.b64encode(bits.astype(dtype, copy=False).tobytes()).decode('ascii')


def gradient_blocks(path, sha, a, b, model, selection):
    args = [model[name] for name in ('n_heads','head_dim','d_ff')]
    current = attributed_arm(path,sha,a['case_id'],*args)
    donor = attributed_arm(path,sha,b['case_id'],*args)
    blocks = {}
    for module, block, raw_name in (('head',29,'head_z'), ('mlp',36,'mlp_activation')):
        raw = current[module+'_activation']
        contribution = (donor[module+'_activation']-raw)*current[module+'_gradient']
        if not np.isfinite(contribution).all() or not np.isfinite(raw).all():
            raise ValueError('归档归因包含无效数值')
        attribution = module+'_attribution'
        fields = {raw_name:None, attribution:None}
        if selection == ('query',block):
            fields = {raw_name:encode(raw,'<f4'),attribution:encode(contribution,'<f4')}
        blocks[str(block)] = {'sha256':sha,'fields':fields,'dtypes':dict.fromkeys(fields,'float32')}
    return blocks


@lru_cache(maxsize=4)
def intervention_arm(path, sha, case_id, ffn):
    with ZipFile(path) as packed:
        if packed.getinfo('variants.npy').file_size > 2048:
            raise ValueError('干预分片的版本索引超限')
        with packed.open('variants.npy') as stream:
            variants = np.lib.format.read_array(stream, allow_pickle=False)
    if variants.tolist() != ['clean','first','last','joint','control','restore']:
        raise ValueError('干预分支顺序与冻结方案不符')
    return case_arrays(path,case_id,{'activation':((len(variants),ffn),'<f4')},64)['activation']


def intervention_blocks(path, sha, case, model, selection):
    values = intervention_arm(path,sha,case['case_id'],model['d_ff'])
    if not np.isfinite(values).all():
        raise ValueError('干预原场包含无效数值')
    fields = {'mlp_activation':None,'mlp_intervention':None}
    if selection == ('query',36):
        fields = {'mlp_activation':encode(values[0],'<f4'),'mlp_intervention':encode(values[3]-values[0],'<f4')}
    return {'36':{'sha256':sha,'fields':fields,'dtypes':dict.fromkeys(fields,'float32')}}


def read_pair_arm(backing, record, entry, model, selection=None):
    plan, receipt = record['plan'], record['receipt']
    method = plan['analysis']['method_version']
    has_attribution = method in {'color-atlas-grad-donor.v2','color-atlas-grad-donor.frame-repair.v1'}
    has_intervention = method in {'color-atlas-mlp-causal.v1','color-atlas-mlp-causal.v2'}
    if method != 'long-color-binding.v1' and not has_attribution and not has_intervention:
        raise ValueError('原场没有已支持的颜色绑定采集协议')
    case_ids = (entry['caseId'], entry['partnerCaseId'])
    if case_ids[0] == case_ids[1]:
        raise ValueError('颜色绑定对照必须是两道题')
    questions, questions_sha = receipt_object(backing, receipt, 'questions', 'questions.jsonl', 16 * 2**20)
    if questions_sha != plan['dataset']['questions_file_sha256']:
        raise ValueError('逐题文本与冻结材料不符')
    results, _ = receipt_object(backing, receipt, 'case_results', 'case_results.jsonl', 16 * 2**20)
    conclusion_file, _ = receipt_object(backing, receipt, 'results', 'conclusion.json', 512 * 2**10)
    conclusion = json.loads(conclusion_file.read_bytes())
    a, b = load_rows(questions, case_ids)
    scored = load_rows(results, case_ids)
    pair = (a, b)
    tokens = [row['token']['ids'] for row in pair]
    differences = [i for i, (x, y) in enumerate(zip(*tokens, strict=True)) if x != y]
    if (a['family_id'] != b['family_id'] or a['expected'] == b['expected'] or a['target'] != b['target']
            or a['token']['read'] != len(tokens[0]) - 1 or a['token']['read'] != b['token']['read']
            or a['token']['slots'] != b['token']['slots'] or differences != a['token']['slots']
            or a['token']['regions'] != b['token']['regions'] or Counter(tokens[0]) != Counter(tokens[1])
            or any(result['run_id'] != entry['run'] or result['family_id'] != row['family_id']
                   or result['input'] != row['prompt'] or result['token_count'] != len(row['token']['ids'])
                   for row, result in zip(pair, scored, strict=True))):
        raise ValueError('原题不是经冻结验证的颜色互换对照')
    shard, sha = receipt_object(backing, receipt, 'native_field', entry['artifact'], 2**30)
    args = [model[k] for k in ('n_layers', 'n_heads', 'n_kv_heads', 'head_dim', 'd_model', 'd_ff')]
    raw = None
    if not has_attribution and not has_intervention:
        raw = native_arm(shard, sha, a['case_id'], *args)
        native_arm(shard, sha, b['case_id'], *args)
    status = conclusion.get('status', '')
    if status == 'prediction_stopped':
        causal_note = '原留出预测未过门，未做原生阻断和恢复'
    elif conclusion.get('intervention'):
        causal_note = '此运行含干预结果，具体覆盖见测试记录'
    else:
        causal_note = '此运行未提供原生阻断和恢复记录'
    rows = []
    positions = [*a['token']['slots'], a['token']['read']]
    for slot, (key, label, pos) in enumerate(zip(
            ('source-0', 'source-1', 'query'), ('第一条记录的颜色', '第二条记录的颜色', '末位查询'),
            positions, strict=True)):
        if (has_attribution or has_intervention) and key!='query':
            rows.append({'key':key,'position':pos,'tokenId':tokens[0][pos],'label':label,'blocks':{}})
            continue
        if has_attribution:
            rows.append({'key':key,'position':pos,'tokenId':tokens[0][pos],'label':label,
                         'blocks':gradient_blocks(shard,sha,a,b,model,selection)})
            continue
        if has_intervention:
            rows.append({'key':key,'position':pos,'tokenId':tokens[0][pos],'label':label,
                         'blocks':intervention_blocks(shard,sha,a,model,selection)})
            continue
        blocks = {}
        for layer in range(model['n_layers']):
            if selection != (key, layer):
                names = ('head_z', 'head_q', 'mlp_gate', 'mlp_value', 'mlp_activation') if key == 'query' else ('head_k', 'head_v')
                blocks[str(layer)] = {'fields': dict.fromkeys(('residual_input', *names))}
                continue
            fields = {'residual_input': encode(raw['hs'][layer, slot])}
            values = {'sha256': sha, 'fields': fields}
            if key == 'query':
                fields.update({public: encode(raw[storage][layer]) for public, storage in (
                    ('head_z', 'head_z'), ('head_q', 'head_q'), ('mlp_gate', 'gate'),
                    ('mlp_value', 'up'), ('mlp_activation', 'activation'))})
                values['regionMass'] = raw['head_mass'][layer].T.tolist()
            else:
                fields.update({field: encode(raw[field][layer, slot]) for field in ('head_k', 'head_v')})
            blocks[str(layer)] = values
        rows.append({'key': key, 'position': pos, 'tokenId': tokens[0][pos], 'label': label, 'blocks': blocks})
    case_effects = None
    if has_intervention and isinstance(scored[0].get('loss'),dict):
        indices = plan['analysis']['selection']['candidate']
        if len(indices)!=8 or len(set(indices))!=8 or any(type(i) is not int or not 0<=i<model['d_ff'] for i in indices):
            raise ValueError('干预组与冻结的原生索引不符')
        case_effects = {'loss':scored[0]['loss'],'targetDose':scored[0]['target_dose'],
                        'controlDose':scored[0]['control_dose'],
                        'passed':conclusion.get('causal',{}).get(a['split'],{}).get('passed') is True,
                        'layer':37,'units':indices}
        control = '同位残差对照' if method.endswith('.v2') else '同层随机单元对照'
        causal_note = f'末位八单元的联合置换、{control}与同址原生恢复'
    return {
        'kind': 'real', 'snapshot': entry['snapshot'], 'run': entry['run'], 'caseId': a['case_id'],
        'generationStep': 0, 'text': a['prompt'], 'defaultRow': 'query', 'rows': rows,
        'receiptSha256': receipt['receipt_sha256'], 'arraySha256': sha,
        'comparison': {'family': a['family_id'], 'partner': entry['partner'], 'target': a['target'],
                       'partnerCaseId': b['case_id'], 'expected': a['expected'],
                       'actual': scored[0]['actual'], 'margin': scored[0]['red_minus_blue'],
                       'hasAttribution':has_attribution,'caseEffects':case_effects,
                       'missing': {'attribution': '已保存 B29 Head 与 B36 MLP 的末位归因' if has_attribution else '本档案只采集了前向原值',
                                   'causal': causal_note,
                                   'vpd': '本档案未训练 VPD 子组件'}},
    }
