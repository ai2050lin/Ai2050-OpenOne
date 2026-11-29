"""Read the observed fields of a verified color-source or relay experiment."""

import json
from functools import lru_cache
from zipfile import ZipFile

import numpy as np

from deploy.workspace_color_replay import encode, receipt_object
from shared.dist_protocol.test_archive import digest

BYPASS = 'color-residual-bypass.v1'
LATE_MLP = 'color-late-mlp.v1'
B39_BOUNDARY = 'color-b39-boundary.v1'
COLOR_CROSS = 'color-cross-components.v1'
WRITE_READ = 'b39-write-read-cross.v1'
SINGLE_TRANSFER = 'b39-single-transfer.v1'
GREEN_ANCHOR = 'b39-green-anchor-transfer.v1'
BRANCH_SOURCES = 'b39-input-attention-sources.v1'
METHODS = {'color-source-receiver.v1', 'scope_binding_relay.v1', BYPASS, LATE_MLP, B39_BOUNDARY, COLOR_CROSS, WRITE_READ, SINGLE_TRANSFER, GREEN_ANCHOR, BRANCH_SOURCES}
VARIANTS = {'clean': '原生基线', 'route': '改读竞争记录', 'matched': '同位等幅对照',
            'value': '只换颜色词位 Value', 'route_delta': '选源改动减原生基线'}
BYPASS_VARIANTS = {'clean': '原生基线', 'route': '改读竞争记录', 'matched': '同位等幅对照',
                   'route_delta': '选源改动减原生基线', 'source': 'B26 直传预测', 'mid': 'B32 接续预测'}
MLP_FIELDS = ('mlp_gate', 'mlp_value', 'mlp_activation')
LIMIT = 16 * 2**20


@lru_cache(maxsize=12)
def rows(path, key, lines):
    with path.open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()] if lines else json.load(stream)
    indexed = {record[key]: record for record in records}
    if len(indexed) != len(records):
        raise ValueError('逐题身份重复')
    return indexed


@lru_cache(maxsize=12)
def arrays(path, sha, maximum=LIMIT):
    with ZipFile(path) as packed:
        members = packed.namelist()
        if len(members) != len(set(members)) or sum(i.file_size for i in packed.infolist()) > maximum:
            raise ValueError('原场字段重复或超过读取预算')
    with np.load(path, allow_pickle=False) as source:
        return dict(source)


@lru_cache(maxsize=8)
def cross_color_contrasts(path, sha):
    return json.loads(path.read_bytes())


def product_comparison(backing, entry, source, case, study):
    record=backing.get(entry['analysisRun'])
    receipt=record.get('receipt') or {}
    plan=record['plan']
    if (record['state']!='completed' or record['archive_state']!='server_verified'
            or plan['analysis']['method_version']!='b39-blue-yellow-product.v1'
            or plan['acquisition']['model_snapshot']!=entry['snapshot'] or receipt.get('run_id')!=entry['analysisRun']
            or receipt.get('plan_sha256')!=digest(plan) or plan['analysis']['selection']['parent']!=entry['run']
            or plan['analysis']['selection']['receipt']!=source['receipt_sha256']):
        raise ValueError('蓝黄预测与本题的原生回执不匹配')
    path,_=receipt_object(backing,receipt,'case_results','case_results.jsonl',LIMIT)
    measured=rows(path,'case_id',True)
    row=measured.get(case)
    if not row or row.get('missing'):
        raise FileNotFoundError('本题不在配对的蓝黄分析范围内')
    arm=study['effects']['B39/group']
    if (row['source_run']!=entry['run'] or row['run_id']!=entry['analysisRun']
            or row['target']!=study['expected'] or row['control']!=arm['control'] or row['edit']!=arm['edit']
            or row['clean']!=arm['restore'] or row['E']!=arm['control']-arm['edit']):
        raise ValueError('逐题分差与原生干预不一致')
    study['productComparison']={k:row.get(k) for k in ('N','C','E','frame','predicted_native')}
    study['productComparison'].update(run=entry['analysisRun'],receipt=receipt['receipt_sha256'])
    study['cases']=[k for k in study['cases'] if k in measured and not measured[k]['missing']]


def cross_role_comparison(backing, entry, source, question, scored, study):
    derived=backing.get(entry['analysisRun'])
    proof=derived.get('receipt') or {}
    plan=derived['plan']
    rules=plan['analysis']['selection']
    if (derived['state']!='completed' or derived['archive_state']!='server_verified'
            or proof.get('run_id')!=entry['analysisRun'] or proof.get('plan_sha256')!=digest(plan)
            or rules['parent']!=entry['run'] or rules['receipt']!=source['receipt_sha256']
            or plan['acquisition']['model_snapshot']!=entry['snapshot']):
        raise ValueError('四色对照与原始采集的回执不一致')
    path,_=receipt_object(backing,proof,'case_results','case_results.jsonl',LIMIT)
    measured=rows(path,'case_id',True)
    row=measured[question['case_id']]
    pos=question['token']['read']
    block,indices=study['sites']['B39/group']
    uid=rules['primary_unit']
    if (rules['units']!=indices or block!=39 or row['source_run']!=entry['run'] or row['run_id']!=entry['analysisRun']
            or row['family_id']!=question['family_id'] or row['target']!=scored['target'] or row['rival']!=scored['rival']
            or row['position']!=pos or row['token_id']!=question['token']['ids'][pos]
            or row['native_file']!=scored.get('native_file') or row['native_row']!=scored.get('native_row')):
        raise ValueError('四色对照的原题、位置或部件不一致')
    values=row['units'].get(str(uid))
    if values:
        p,sha=receipt_object(backing,source,'native_field',row['native_file'],LIMIT)
        native=arrays(p,sha)['b39'][row['native_row'],:,indices.index(uid)]
        if not np.array_equal(native,[values[k] for k in ('G','U','A')]):
            raise ValueError('四色对照的缓存原值与原场不符')
        for pair in row['contrasts']:
            other=measured[pair['other']]
            if other['family_id']!=row['family_id'] or other['frame']!=row['frame'] or other['run_id']!=row['run_id']:
                raise ValueError('配对原题与本题家族或运行不同')
            delta=values[pair['field']]-other['units'][str(uid)][pair['field']]
            if pair['delta']!=(delta if pair['side']=='first' else -delta):
                raise ValueError('配对差与所选两道原题不符')
    study['roleComparison']=dict(unit=uid,values=values,pairs=row['contrasts'],missing=row['missing'],
        target=row['target'],rival=row['rival'],receipt=proof['receipt_sha256'],evidenceStatus=proof['evidence_status'])


def field(sha, vectors, indices=None, region_mass=None):
    data = {'sha256': sha, 'fields': {}, 'dtypes': {}}
    for name, vector in vectors.items():
        if vector is not None and not np.isfinite(vector).all():
            raise ValueError('原场包含无效数值')
        dtype = 'bf16' if vector is not None and vector.dtype.str == '<u2' else 'float32'
        data['fields'][name] = None if vector is None else encode(vector, '<u2' if dtype == 'bf16' else '<f4')
        data['dtypes'][name] = dtype
    if indices is not None:
        data['mlpIndices'] = indices
    if region_mass is not None:
        data['regionMass'] = region_mass
    return data


def color_fields(backing, plan, receipt, model, question, scored, summary, selection):
    bypass = plan['analysis']['method_version'] == BYPASS
    rules = plan['analysis']['selection']
    source, head = rules['source']
    units = rules['candidate']
    receiver = rules['receiver'] if bypass else next(b for b in plan['acquisition']['capture']['layers'] if b != source)
    mid = rules.get('mid')
    panel = f"{question['split']}-{question['contrast']}"
    result = scored.get(panel)
    if not result:
        raise FileNotFoundError('本题未保存通过行为门的原场')
    filename = f'{panel}-field.npz'
    pos = question['token']['read']
    ids = question['token']['ids']
    if (result['file'] != filename or scored['input'] != question['prompt']
            or scored['run_id'] != receipt['run_id'] or scored['family_id'] != question['family_id']
            or scored['token_count'] != len(ids) or pos != len(ids) - 1 or pos < 0
            or len(units) != len(set(units)) or not units
            or any(type(i) is not int or not 0 <= i < model['d_ff'] for i in units)
            or not 0 <= head < model['n_heads'] or not 0 <= source < receiver < model['n_layers']
            or (bypass and not source < mid < receiver)):
        raise ValueError('来源实验的原题、读出位置或组件与冻结材料不符')
    path, sha = receipt_object(backing, receipt, 'native_field', filename, LIMIT)
    raw = arrays(path, sha)
    case_ids = raw['case_ids']
    row = result['row']
    if not (case_ids.ndim == 1 and 0 <= row < len(case_ids) and case_ids.tolist().count(question['case_id']) == 1
            and case_ids[row] == question['case_id']):
        raise ValueError('来源实验的分片索引与逐题结果不符')
    n = len(case_ids)

    def read(name, shape):
        values = raw[name]
        if values.shape != (n, *shape) or values.dtype.str != '<f4':
            raise ValueError('来源实验的原场轴或精度与冻结结构不符')
        return values[row]

    masses = read('source_mass', (2,))
    if np.any(~np.isfinite(masses) | (masses < 0) | (masses > 1)):
        raise ValueError('归档注意力质量超出范围')
    region_mass = [[float(mass) if h == head else None for h in range(model['n_heads'])] for mass in masses]
    delta = read('source_write_delta', (model['d_model'],))
    variants = BYPASS_VARIANTS if bypass else VARIANTS
    native = {variant: read('B36_' + variant, (3, len(units))) for variant in variants if variant != 'route_delta'}
    native['route_delta'] = native['route'] - native['clean']
    mid_delta = read('mid_delta', (model['d_model'],)) if bypass else None
    readouts = []
    for key, label in variants.items():
        is_selected = selection == (key, receiver)
        vectors = {name: native[key][i] if is_selected else None for i, name in enumerate(MLP_FIELDS)}
        if bypass and key == 'route_delta':
            vectors['residual_intervention'] = read('receiver_delta', (model['d_model'],)) if is_selected else None
        blocks = {str(receiver): field(sha, vectors, units)}
        if key == 'clean':
            blocks[str(source)] = field(sha, {}, region_mass=region_mass)
        elif key == 'route_delta':
            blocks[str(source)] = field(sha, {'residual_intervention': delta if selection == (key, source) else None})
            if bypass:
                blocks[str(mid)] = field(sha, {'residual_intervention': mid_delta if selection == (key, mid) else None})
        readouts.append({'key': key, 'position': pos, 'tokenId': ids[pos], 'label': label, 'blocks': blocks})
    forecast = raw.get('predictions')
    counter = None
    if forecast is not None:
        if forecast.shape != (n, 3, len(units)+1) or forecast.dtype.str != '<f8' or not np.isfinite(forecast[row]).all():
            raise ValueError('留出预测与冻结输出轴不符')
        counter = {'units': units, 'actual': native['route_delta'][2].tolist(),
                   'predicted': forecast[row, 1, 1:].tolist(), 'baseline': forecast[row, 0, 1:].tolist()}
    details = {
        'family': question['family_id'], 'expected': question['expected'], 'actual': scored['free_text'],
        'correct': scored['free_correct'], 'margin': result['margin'], 'top1': result['top1'],
        'source': {'layer': source+1, 'module': 'attn', 'index': head},
        'receiver': {'layer': receiver+1, 'module': 'mlp', 'index': units[-1]},
        'residual': {'layer': source+1, 'module': 'hs', 'index': int(np.argmax(np.abs(delta)))},
        'effect': summary['effects'].get(panel), 'prediction': summary['prediction'].get(panel), 'counter': counter,
        'missing': '只采集 B26/H36 的两条记录注意力合计、B26 写入差，以及 B36 八单元的 G/U/A。下游救援未启动。',
    }
    if bypass:
        predictions = details.pop('prediction')
        counter = None
        if predictions:
            guesses = {name:raw['forecast_'+name] for name in ('source','mid','text_dose')}
            if any(values.shape!=(n, 1+len(units)) or not np.isfinite(values[row]).all() for values in guesses.values()):
                raise ValueError('接续预测的输出轴与冻结单元不符')
            counter = {'units':units,'actual':native['route_delta'][2].tolist(),
                       **{name:values[row,1:].tolist() for name,values in guesses.items()}}
        if details['effect']:
            details['effect']['route_minus_matched'] = details['effect']['effect']
        colors = {token: color+('色' if i else '') for color, ids in question['choices'].items()
                  for i, token in enumerate(ids)}
        details.update(predictors=predictions, counter=counter, supported=summary['supported_predictors'],
            mid={'layer':mid+1,'module':'hs','index':int(np.argmax(np.abs(mid_delta)))},
            outputs={arm:colors.get(result['top1'][arm],f"token {result['top1'][arm]}")
                     for arm in ('clean','route','matched')},
            missing='只展示实测末位写入差、B36 八单元及明确标记的预测值。'
                    + ('B36 局部恢复的输出分差随原题保存。' if summary['rescue'] else '整体预测门未通过，未执行 B36 双臂恢复。'),
            recovery=scored.get('rescue-'+panel,{}).get('margin'))
    return readouts, sha, details


def relay_fields(backing, plan, receipt, model, question, scored, summary, selection):
    layers = plan['analysis']['selection']['layers']
    case = question['id']
    pos = question['query'] - 1
    if (scored['arm'] != 'baseline' or any(scored[key] != question[key]
            for key in ('id', 'family', 'scope', 'target', 'orientation', 'frame', 'gold'))
            or not 0 <= pos < len(question['tokens']) or any(not 0 <= b < model['n_layers'] for b in layers)):
        raise ValueError('中立段读出与冻结原题不符')
    matched = []
    for item in receipt['artifacts']:
        if item['role'] != 'native_field' or item['availability'] != 'uploaded':
            continue
        path, sha = receipt_object(backing, receipt, 'native_field', item['name'], LIMIT)
        raw = arrays(path, sha)
        ids = raw['case_id']
        if ids.ndim != 1:
            raise ValueError('中立段分片没有一维题目索引')
        for index in np.flatnonzero(ids == case):
            if (raw['blocks'].tolist() != layers or raw['token'].shape != ids.shape or raw['token'][index] != pos
                    or raw['relay_bf16'].shape != (len(ids), len(layers), model['d_model'])
                    or raw['relay_bf16'].dtype.str != '<u2'):
                raise ValueError('中立段分片的位置、精度或形状不符')
            matched.append((raw['relay_bf16'][index], sha))
    if len(matched) != 1:
        raise FileNotFoundError('不能唯一定位本题的中立段原场')
    native, sha = matched[0]
    blocks = {str(b): field(sha, {'residual_output': native[i] if selection == ('relay', b) else None})
              for i, b in enumerate(layers)}
    statistics = summary['discovery_behavior']
    return [{'key': 'relay', 'position': pos, 'tokenId': question['tokens'][pos],
             'label': '提问前中立段末位', 'blocks': blocks}], sha, {
        'family': question['family'], 'expected': scored['choices'][question['gold']], 'actual': scored['actual'],
        'correct': scored['correct'], 'margin': {'clean': scored['margin']}, 'scope': question['scope'],
        'relayLayers': [b+1 for b in layers], 'behavior': statistics['cells'],
        'missing': '档案来源行为未过门。只采集中立段末位的三层残差，未执行留出预测、两路阻断或恢复。',
    }


def late_fields(backing, plan, receipt, model, question, scored, summary, selection):
    panel = question['study_split']
    result = scored.get(panel)
    if not result or scored['input']!=question['prompt'] or scored['run_id']!=receipt['run_id']:
        raise FileNotFoundError('无同题晚层原场')
    pos = question['token']['read']
    ids = question['token']['ids']
    layers = plan['analysis']['selection']['layers']
    if pos!=len(ids)-1 or pos<0 or len(set(layers))!=len(layers) or any(not 0<=b<model['n_layers'] for b in layers):
        raise ValueError('晚层读出与冻结 token 或快照不符')
    name = f'{panel}-field.npz'
    if result['file']!=name:
        raise ValueError('晚层分片与逐题记录不符')
    path, sha = receipt_object(backing, receipt, 'native_field', name, 32*2**20)
    raw = arrays(path,sha,32*2**20)
    case_ids = raw['case_ids']
    row = result['row']
    if not (case_ids.ndim==1 and 0<=row<len(case_ids) and case_ids[row]==question['case_id']
            and case_ids.tolist().count(question['case_id'])==1):
        raise ValueError('晚层分片不能唯一定位原题')

    def vector(key, shape):
        arr = raw[key]
        if arr.dtype.str!='<f4' or arr.shape!=(len(case_ids),*shape) or not np.isfinite(arr[row]).all():
            raise ValueError('晚层原值精度、轴或数值不符')
        return arr[row]

    write = vector('writes',(len(layers),2,model['d_model']))
    scores = vector('scores',(len(layers),2))
    initial = vector('initial',(model['d_model'],))
    terminal = vector('final_delta',(model['d_model'],))
    formula = [('mlp_write','MLP 写入变化',write[:,1],layers),('attn_write','注意力写入变化',write[:,0],layers),
               ('late_input','B32 入块残差差',initial[None,:],layers[:1]),
               ('late_output','末层出块残差差',terminal[None,:],layers[-1:])]
    readouts = []
    links = {}
    for key,label,values,blocks in formula:
        readouts.append({'key':key,'position':pos,'tokenId':ids[pos],'label':label,
            'blocks':{str(block):field(sha,{'residual_intervention':values[i] if selection==(key,block) else None})
                      for i,block in enumerate(blocks)}})
        links[key]=[{'layer':block+1,'module':'hs','index':int(np.argmax(abs(values[i])))}
                    for i,block in enumerate(blocks)]
    candidate = summary.get('candidate')
    receiver = None
    if candidate and 'unit_clean' in raw:
        block,units = candidate['mlp'],candidate['units']
        if (block not in layers or len(set(units))!=len(units)
                or any(type(i) is not int or not 0<=i<model['d_ff'] for i in units)):
            raise ValueError('冻结 MLP 单元与结构不符')
        clean,route = (vector(key,(3,len(units))) for key in ('unit_clean','unit_route'))
        for key,label,values in (('mlp_clean','原生神经元',clean),('mlp_route','改读后的神经元',route),
                                 ('route_delta','神经元改读减原生',route-clean)):
            readouts.append({'key':key,'position':pos,'tokenId':ids[pos],'label':label,'blocks':{
                str(block):field(sha,{name:values[i] if selection==(key,block) else None for i,name in enumerate(MLP_FIELDS)},units)}})
        receiver = {'layer':block+1,'module':'mlp','index':units[int(np.argmax(abs(route[2]-clean[2])))]}
    colors = {token: color+('色' if i else '') for color, tokens in question['choices'].items()
              for i, token in enumerate(tokens)}
    return readouts,sha,dict(late=True,family=question['family_id'],expected=question['expected'],
        actual=scored.get('free_text',scored.get('actual')),correct=scored.get('free_correct',False),
        panel=panel,blocks=layers,sites=links,layerScores=scores.tolist(),candidate=candidate,receiver=receiver,
        outputs={arm:colors.get(token,f'token {token}') for arm,token in result['top1'].items()},
        top1=result['top1'],margin=result['margin'],causal=summary['causal'].get(panel),
        numeric=summary['numerical'].get(panel),factor=scored.get('factor-'+panel,{}).get('margin'),
        missing='逐层写入的分差归因为末端梯度估计，范围内干预效果可查本题实际分差与新家族对照。'
                + (' 已见翻转题只作诊断。' if panel=='diagnostic' else ' 未采集的位置无原场。'))


def boundary_fields(backing, plan, receipt, model, question, scored, summary, selection):
    panel = question['panel']
    if (panel not in ('diagnostic',*plan['analysis']['selection']['frames'])
        or question['prompt']!=scored['input'] or receipt['run_id']!=scored['run_id']
        or scored['panel']!=panel or 'native_row' not in scored):
        raise FileNotFoundError('无同题 B39 原场')
    path,sha=receipt_object(backing,receipt,'native_field',panel+'-b39.npz',16*2**20)
    raw=arrays(path,sha,16*2**20)
    idx=scored['native_row']
    cases=raw['case_ids'].tolist()
    units=raw['units'].tolist()
    block=summary['candidate']['mlp']
    pos=question['token']['read']
    token=question['token']['ids'][pos]
    if (not 0<=idx<len(cases) or len(cases)!=len(set(cases)) or cases[idx]!=question['case_id']
        or units!=summary['candidate']['units'] or len(set(units))!=len(units)
        or not all(isinstance(u,int) and 0<=u<model['d_ff'] for u in units)
        or block!=39 or block>=model['n_layers'] or pos!=len(question['token']['ids'])-1
        or raw['original'].shape!=(len(cases),6,len(units))):
        raise ValueError('B39 原题、token 或候选索引不符')
    labels={'diagnostic':'已见原题','natural':'天然临界','routed':'选源改读临界','paired':'配对输入插值临界'}
    readouts=[]
    def add(key,label,values):
        if values.shape!=(3,len(units)) or values.dtype.str!='<f4' or not np.isfinite(values).all():
            raise ValueError('B39 单元原值缺失或维度不符')
        val={name:values[i] if selection==(key,block) else None for i,name in enumerate(MLP_FIELDS)}
        readouts.append(dict(key=key,label=label,position=pos,tokenId=token,blocks={str(block):field(sha,val,units)}))
    state=raw['original'][idx]
    add('clean','原生',state[:3])
    add('route','选源改读',state[3:])
    add('route_delta','改读减原生',state[3:]-state[:3])
    if question['case_id']==summary['candidate']['source']:
        attribution_path,grad_sha=receipt_object(backing,receipt,'native_field','diagnostic-attribution.npz',2*2**20)
        gradient=arrays(attribution_path,grad_sha,2*2**20)['scores']
        if gradient.shape!=(model['d_ff'],) or gradient.dtype.str!='<f4' or not np.isfinite(gradient).all():
            raise ValueError('B39 梯度归因维度或原值不符')
        key='boundary_gradient'
        readouts.append(dict(key=key,label='整层梯度归因',position=pos,tokenId=token,blocks={str(block):
            field(grad_sha,{'mlp_attribution':gradient if selection==(key,block) else None})}))
    for condition in scored['conditions']:
        v=raw[f'{idx}_{condition}']
        add(condition+'_base',labels[condition]+' · 原状态',v[:3])
        add(condition+'_donor',labels[condition]+' · 供体',v[3:])
    colors={i:hue+('色' if j else '') for hue,ids in question['choices'].items() for j,i in enumerate(ids)}
    return readouts,sha,dict(boundary=True,expected=question['expected'],panel=panel,screen=scored['screen'],
        conditions=scored['conditions'],numeric=summary['numeric'][panel],behavior=summary['behavior'].get(panel),
        actual=scored.get('free_text',scored.get('actual')),colorTokens=colors,units=units,
        eligible=scored['eligible'],receiver=dict(layer=block+1,module='mlp',index=units[0]))


def cross_color_fields(backing, plan, receipt, model, question, scored, summary, selection):
    pos = question['token']['read']
    ids = question['token']['ids']
    if (receipt['run_id'] != scored['run_id'] or question['prompt'] != scored['input']
            or pos != len(ids)-1 or question['family_id'] != scored['family_id']
            or question['palette'] != scored['palette'] or question['expected'] != scored['target']):
        raise ValueError('跨色记录的原题、读出或运行不一致')
    sites = plan['analysis']['selection']['sites']
    panel = question['split'] + question['palette']
    base = dict(crossColor=True, expected=scored['target'], actual=scored['free_text'],
                palette=scored['palette'], effects=scored['effects'], classified=summary.get('classified',{}),
                sites=sites, missing=scored['missing'], numeric=summary['numeric'].get(panel),
                passed=summary['behavior'][panel]['passed'], choices=question['choices'])
    def row(key, label, blocks):
        return dict(key=key,label=label,position=pos,tokenId=ids[pos],blocks=blocks)
    if not scored.get('native_file'):
        if not scored.get('missing') or scored['effects']:
            raise ValueError('跨色记录缺少可追溯的原场或缺测原因')
        return [row('clean','自然作答',{})],None,base
    path,sha = receipt_object(backing,receipt,'native_field',scored['native_file'],LIMIT)
    raw = arrays(path,sha)
    idx = scored['native_row']
    cases = raw['case_ids'].tolist()
    parent, arm = question['parent_case'].rsplit('-',1)
    partner = f"{parent}-{1-int(arm)}-{question['palette']}"
    if (not 0 <= idx < len(cases) or len(set(cases)) != len(cases) or cases[idx] != question['case_id']
            or idx^1 >= len(cases) or cases[idx^1] != partner):
        raise ValueError('跨色原题与配对供体索引不符')
    block,head_indices=sites['B26/H36']
    head,=head_indices
    if not 0<=head<model['n_heads'] or block>=model['n_layers']:
        raise ValueError('无有效来源头')
    def head_field(key, array, masses=None):
        values=raw[array][idx]
        if values.shape!=(model['head_dim'],) or values.dtype!=np.float32 or not np.isfinite(values).all():
            raise ValueError('来源头通道原值无效')
        bits=values.view('<u4')
        if np.any(bits & 65535):
            raise ValueError('头原值不是原生 BF16')
        packed=(bits>>16).astype('<u2') if selection==(key,block) else None
        return field(sha,{'head_z':packed},region_mass=masses) | dict(partialHead=head)
    probabilities=raw['mass'][idx]
    if probabilities.shape!=(2,) or not np.isfinite(probabilities).all() or np.any((probabilities<0)|(probabilities>1)):
        raise ValueError('来源区注意力质量无效')
    masses=[[float(m) if h==head else None for h in range(model['n_heads'])] for m in probabilities]
    clean={str(block):head_field('clean','head',masses)}
    donor={}
    for name,(b,units) in sites.items():
        if not name.endswith('/group'):
            continue
        if not 0<=b<model['n_layers'] or not units or len(units)!=len(set(units)) or not all(0<=i<model['d_ff'] for i in units):
            raise ValueError('冻结单元地址无效')
        values=raw[f'b{b}']
        if values.shape!=(len(cases),3,len(units)) or values.dtype!=np.float32:
            raise ValueError('冻结单元原场轴不符')
        for key,dest,index in [('clean',clean,idx),('donor',donor,idx^1)]:
            dest[str(b)]=field(sha,{m:values[index,i] if selection==(key,b) else None
                                     for i,m in enumerate(MLP_FIELDS)},units)
    return [row('clean','本题原生',clean),row('donor','换色供体的原生单元',donor),
            row('route','改读后的 Head',{str(block):head_field('route','rerouted_head')})],sha,base


def write_read_fields(backing, plan, receipt, model, question, scored, summary, selection):
    pos=question['token']['read']
    ids=question['token']['ids']
    block,=plan['acquisition']['capture']['layers']
    units=plan['analysis']['selection']['units']
    case=question['case_id']
    if (not 0<=block<model['n_layers'] or len(units)!=len(set(units)) or not units
            or any(type(u) is not int or not 0<=u<model['d_ff'] for u in units)
            or pos!=len(ids)-1 or question['prompt']!=scored['input'] or scored['run_id']!=receipt['run_id']
            or question['family_id']!=scored['family_id'] or question['expected']!=scored['target']):
        raise ValueError('交叉读写的原题、部件或运行身份不匹配')
    study=dict(writeRead=True,expected=question['expected'],actual=scored['free_text'],units=units,
               frame=question['frame'],receiver=dict(layer=block+1,module='mlp',index=units[0]),missing=scored['missing'])
    def row(key,label,fields):
        return dict(key=key,label=label,position=pos,tokenId=ids[pos],blocks=fields)
    if study['missing']:
        return [row('behavior','行为记录',{})],None,study
    i=scored['native_row']
    filename=scored['native_file']
    if not filename.startswith('clean-') or scored['position']!=pos or scored['token_id']!=ids[pos]:
        raise ValueError('原场未对齐')
    def load(name):
        path,sha=receipt_object(backing,receipt,'native_field',name,LIMIT)
        raw=arrays(path,sha)
        names=raw['case_ids'].tolist()
        if not (len(names)==len(set(names))==4 and 0<=i<4 and names[i]==case):
            raise ValueError('原场分片与原题不匹配')
        return raw,sha,names
    clean,sha,names=load(filename)
    writes,write_sha,write_names=load(filename.replace('clean-','write-',1))
    if (names!=write_names or clean['gua'].shape!=(4,3,len(units)) or clean['gua'].dtype.str!='<f4'
            or names[i^2]!=scored['crossed']['other']['writer'] or names[i]!=scored['crossed']['own']['writer']):
        raise ValueError('供体索引不匹配')
    readouts=[]
    for key,label,j in [('clean','本题四单元',i),('donor','换色供体四单元',i^1)]:
        v=clean['gua'][j]
        fields={m:v[k] if selection==(key,block) else None for k,m in enumerate(MLP_FIELDS)}
        readouts.append(row(key,label,{str(block):field(sha,fields,units)}))
    for key,label in [('G','单换 G 写入差'),('U','单换 U 写入差'),('GU','同时换 G/U 写入差')]:
        values=writes[key]
        if values.shape!=(4,model['d_model']) or values.dtype.str!='<f4':
            raise ValueError('实际写入残差尺寸不匹配')
        fields={'residual_intervention':values[i] if selection==(key,block) else None}
        readouts.append(row(key,label,{str(block):field(write_sha,fields)}))
    study.update(effects=scored['effects'],crossed=scored['crossed'],forecasts=scored['forecasts'],
                 worst=summary['panels'][question['frame']+question['expected']].get('worst'))
    return readouts,sha,study


def single_transfer_fields(backing, plan, receipt, model, question, scored, summary, selection):
    case=question['case_id']
    pos=question['token']['read']
    token=question['token']['ids'][pos]
    block,=plan['acquisition']['capture']['layers']
    rules=plan['analysis']['selection']
    units=rules['units']
    green_anchor=plan['analysis']['method_version']==GREEN_ANCHOR
    groups={'single':[units.index(rules['primary'])]} if green_anchor else rules['groups']
    if (question['prompt']!=scored['input'] or plan['acquisition']['model_snapshot']!=model['model_snapshot']
            or question['family_id']!=scored['family_id'] or scored['run_id']!=receipt['run_id']
            or scored['target']!=question['expected'] or scored['frame']!=question['frame']
            or (scored['position'],scored['token_id'])!=(pos,token) or len(units)!=len(set(units))
            or not all(0<=u<model['d_ff'] for u in units) or not 0<=block<model['n_layers']):
        raise ValueError('单元干预与冻结题目或部件身份不符')
    source=scored['native_file']; i=scored['native_row']
    if not source.startswith('clean-') or not 0<=i<4:
        raise ValueError('基线分片身份不符')
    path,sha=receipt_object(backing,receipt,'native_field',source,LIMIT)
    baseline=arrays(path,sha)
    ids=baseline['case_ids'].tolist()
    if len(set(ids))!=4 or ids[i]!=case or baseline['gua'].shape!=(4,3,len(units)):
        raise ValueError('基线原题或单元维度不符')
    study=dict(singleTransfer=True,expected=scored['target'],actual=scored['free_text'],units=units,
               receiver=dict(layer=block+1,module='mlp',index=units[groups['single'][0]]),
               missing=scored.get('missing'),effects=scored['effects'],groups={k:[units[j] for j in idx] for k,idx in groups.items()})
    def row(key,label,data):
        return dict(key=key,label=label,position=pos,tokenId=token,blocks={str(block):data})
    out=[]
    for key,label,j in [('clean','本题基线',i),('donor','换色供体基线',i^1)]:
        data=field(sha,{m:baseline['gua'][j,n] if selection==(key,block) else None for n,m in enumerate(MLP_FIELDS)},units)
        out.append(row(key,label,data))
    if green_anchor:
        primary=rules['primary']
        index=units.index(primary)
        center=scored['unit']
        qcolors=question['all_choices']
        if (pos!=len(question['token']['ids'])-1 or scored['palette']!=question['palette']
                or scored['rival']!=question['assigned'][1-question['target']]
                or not np.array_equal([center[k] for k in ('G','U','A')],baseline['gua'][i,:,index])
                or set(qcolors)!=set('红蓝绿黄') or any(len(ids)!=2 for ids in qcolors.values())):
            raise ValueError('固定绿色的目标、单元原值或词表索引不符')
        logits=baseline['logits']
        if (logits.ndim!=2 or logits.shape[0]!=len(ids) or int(np.argmax(logits[i]))!=scored['clean']['top']
                or any(not np.array_equal(logits[i,tokens],scored['clean']['groups'][c]['tokens'])
                       for c,tokens in qcolors.items())):
            raise ValueError('词表基线与本题逐词原值不一致')
        study.update(greenAnchor=True,rival=scored['rival'],palette=scored['palette'],clean=scored['clean'],
                     unitValues=center,predictions=scored['predictions'],choices=qcolors,
                     pairId=ids[i^1],freeCorrect=scored['free_correct'])
    if study['missing']:
        return out,sha,study
    p,write_sha=receipt_object(backing,receipt,'native_field',source.replace('clean-','write-',1),LIMIT)
    raw=arrays(p,write_sha)
    if raw['case_ids'].tolist()!=ids or ids[i^1]!=scored['donor']:
        raise ValueError('干预与供体原题不匹配')
    arm_groups=[('single','单元独自')] if green_anchor else [('single','单元独自'),('rest','其余三者'),('four','全部四者')]
    for group,label in arm_groups:
        for arm in ('G','U','GU'):
            effect=arm if green_anchor else group+'_'+arm
            for prefix,title,dose in [('',label,'dose'),('control_','等幅对照 · '+label,'control_dose')]:
                key=prefix+effect
                v=raw[key]
                if v.dtype.str!='<f4' or v.shape!=(4,model['d_model']):
                    raise ValueError('实际写入维度不符')
                chosen=selection==(key,block)
                if chosen and not np.isclose(np.linalg.norm(v[i]),scored['effects'][effect][dose],rtol=1e-5):
                    raise ValueError('实际位移与登记剂量不同')
                out.append(row(key,title+' · '+arm,field(write_sha,{'residual_intervention':v[i] if chosen else None})))
    if green_anchor:
        if (scored['write_file']!=source.replace('clean-','write-',1)
                or not all(scored['effects'][arm]['restored'] for arm in ('G','U','GU'))):
            raise ValueError('缺少同题干预或原生恢复记录')
        key=scored['frame']+' '+scored['target']+scored['rival']+' 单换'
        cell=summary['cells'][key]
        failing=cell['counterexamples'] or cell['missing']
        study.update(cellPass=cell['passed'],failedCase=failing[0] if failing else None,
                     primaryArm='G' if scored['target']=='绿' else 'U')
        return out,sha,study
    cell=summary['cells'][scored['frame']+scored['target']]
    study.update(worst=cell['worst'],structurePass=scored['structure_pass'],outputPass=scored['output_pass'],
                 forecast=scored['forecast'],largeArm=scored['large_arm'])
    return out,sha,study


@lru_cache(maxsize=8)
def vocabulary_packet(path, sha):
    return json.loads(path.read_bytes())


def green_analysis(backing, entry, source, question, scored, study, method):
    record = backing.get(entry['analysisRun'])
    proof = record.get('receipt') or {}
    plan = record['plan']
    rules = plan['analysis']['selection']
    if (record['state'] != 'completed' or record['archive_state'] != 'server_verified'
            or plan['analysis']['method_version'] != method
            or proof.get('run_id') != entry['analysisRun'] or proof.get('plan_sha256') != digest(plan)
            or plan['acquisition']['model_snapshot'] != entry['snapshot'] or rules['parent'] != entry['run']
            or rules['receipt'] != source['receipt_sha256'] or rules['unit'] != study['receiver']['index']
            or rules['block'] + 1 != study['receiver']['layer']):
        raise ValueError('二次分析与本次原生采集不匹配')
    case = question['case_id']
    path, _ = receipt_object(backing, proof, 'case_results', 'case_results.jsonl', LIMIT)
    measured_rows = rows(path, 'case_id', True)
    row = measured_rows.get(case)
    if not row:
        raise FileNotFoundError('此原题没有归档的二次分析')
    if (row['run_id'] != entry['analysisRun'] or row['source_run'] != entry['run']
            or row['source_file'] != scored['native_file'] or row['native_row'] != scored['native_row']
            or any(row[k] != scored[k] for k in ('family_id','frame','target','rival','position','token_id'))):
        raise ValueError('二次分析与原题或词位不匹配')
    return record, proof, measured_rows, row


def add_green_dose_audit(backing, entry, source, question, scored, study):
    record, proof, _, row = green_analysis(backing,entry,source,question,scored,study,'b39-green-dose-origin.v1')
    if row['donor'] != scored['donor']:
        raise ValueError('剂量与供体不匹配')
    for arm in ('G','U','GU'):
        measured, parent = row['arms'][arm], study['effects'][arm]
        if (measured['matched'] != parent['matched'] or not np.allclose(
                [measured['dose'], measured['control']], [parent['dose'], parent['control_dose']], rtol=1e-6, atol=1e-6)):
            raise ValueError('剂量与原题原生对照不一致')
    path, sha = receipt_object(backing, proof, 'results', 'conclusion.json', LIMIT)
    report = vocabulary_packet(path, sha)
    if report['run_id'] != entry['analysisRun'] or report['source_receipt'] != source['receipt_sha256']:
        raise ValueError('剂量结论与原场回执不一致')
    failures = report['half_step']['cases']
    study['doseAudit'] = dict(run=record['id'], receipt=proof['receipt_sha256'], evidenceStatus=proof['evidence_status'],
                              arms=row['arms'], focusCase=next((f['case_id'] for f in failures), None),
                              counterCase=next((f['case_id'] for f in failures if f['half_share'] < .5), None))


def add_green_input_coordinates(backing, entry, source, question, scored, study, readouts, selection, model):
    record, proof, measured, row = green_analysis(backing,entry,source,question,scored,study,'b39-gate-input-coordinates.v1')
    path, sha = receipt_object(backing,proof,'derived','coordinate-fields.npz',LIMIT)
    data = arrays(path,sha)
    n, w, ids = data['normalized'], data['weights'], data['case_ids']
    i = row['field_row']
    if (n.shape != (len(measured),model['d_model']) or w.shape != (2,model['d_model']) or ids[i] != row['case_id']
            or row['raw'] != [scored['unit']['G'],scored['unit']['U']]):
        raise ValueError('输入坐标与当前神经元原值不匹配')
    path, summary_sha = receipt_object(backing,proof,'results','conclusion.json',LIMIT)
    report = vocabulary_packet(path, summary_sha)
    if report['run_id']!=record['id'] or report['source_receipt']!=source['receipt_sha256']:
        raise ValueError('输入坐标结论回执不符')
    pair = row['pair']
    packet = dict(raw=row['raw'], dot=row['dot'], run=record['id'], receipt=proof['receipt_sha256'],
                  state=report['science_state'], pair=None)
    study['inputCoordinates'] = packet
    readouts[:] = readouts[:1]
    views = [('normalized','归一化输入'),('gate_terms','G 逐坐标读入'),('value_terms','U 逐坐标读入')]
    if pair:
        blue, yellow = (measured[pair[key]] for key in ('blue','yellow'))
        if (row['case_id'] not in (blue['case_id'],yellow['case_id']) or any(
                r['run_id']!=record['id'] or ids[r['field_row']]!=r['case_id']
                or any(r[k]!=row[k] for k in ('family_id','frame','position','token_id')) for r in (blue,yellow))):
            raise ValueError('输入差的配对原题不符')
        panel = report['panels'][pair['kind']+'-'+row['frame']]
        peer = yellow if row['case_id']==blue['case_id'] else blue
        packet['pair'] = {k:pair[k] for k in ('kind','channel','selected','true','pred','baseline','control_reason')}
        packet['pair'].update(other=peer['case_id'], panelPassed=panel['passed'], worst=panel.get('worst'))
        views.extend([('gate_delta','G 输入项差（蓝配色减黄配色）'),('value_delta','U 输入项差（蓝配色减黄配色）')])
    elif report['science_state']!='numeric_gate_failed':
        raise ValueError('输入配对缺失')
    for key,label in views:
        vector=None
        if selection==(key,39):
            if key=='normalized':
                vector=n[i]
            else:
                values=n[i] if key.endswith('terms') else n[blue['field_row']].astype(float)-n[yellow['field_row']]
                vector=values*w[0 if key.startswith('gate') else 1]
        data_field=field(sha,{'input_read_coordinate':vector})
        readouts.append(dict(key=key,label=label,position=row['position'],tokenId=row['token_id'],blocks={'39':data_field}))


def add_color_readout(backing, entry, source, question, scored, study):
    record=backing.get(entry['analysisRun'])
    proof=record.get('receipt') or {}
    plan=record['plan']
    rules=plan['analysis']['selection']
    if (record['state']!='completed' or record['archive_state']!='server_verified'
            or plan['analysis']['method_version']!='b39-color-vocabulary-readout.v1'
            or plan['acquisition']['model_snapshot']!=entry['snapshot'] or rules['units']!=study['units']
            or rules['parent']!=entry['run'] or rules['receipt']!=source['receipt_sha256']
            or proof.get('run_id')!=entry['analysisRun'] or proof.get('plan_sha256')!=digest(plan)):
        raise ValueError('词表读出与原生干预的身份不匹配')
    p,_=receipt_object(backing,proof,'case_results','case_results.jsonl',LIMIT)
    case=question['case_id']
    row=rows(p,'case_id',True)[case]
    if (row['run_id']!=entry['analysisRun'] or row['source_run']!=entry['run']
            or row['source_row']!=scored['native_row'] or row['token_id']!=scored['token_id']
            or row['position']!=scored['position'] or row['family_id']!=question['family_id']
            or row['target']!=question['expected'] or row['frame']!=question['frame']):
        raise ValueError('词表数值与原题未对齐')
    p,sha=receipt_object(backing,proof,'derived',row['file'],LIMIT)
    packet=vocabulary_packet(p,sha)
    i=row['source_row']
    detail=packet['rows'][i]
    donor=packet['rows'][i^1]
    if (packet['source']!=entry['run'] or packet['run']!=row['run_id'] or detail['case_id']!=case
            or donor['case_id']!=scored['donor'] or detail['choices']!=question['choices']
            or detail['position']!=row['position'] or detail['token_id']!=row['token_id']
            or set(detail['arms'])!=set(scored['effects']) or detail['baseline']['top']!=scored['actual_token_id']):
        raise ValueError('供体、候选词或干预组身份不符')
    for key,effect in scored['effects'].items():
        arm=detail['arms'][key]
        expected=-effect['net'] if question['expected']=='蓝' else effect['net']
        if (arm['matched']!=effect['matched'] or abs(arm['net']['raw']['margin']-expected)>1e-5
                or arm['edit']['top']!=effect['edit_token'] or arm['control']['top']!=effect['control_token']):
            raise ValueError('编辑和旋转对照的词表重演与原始读数不同')
    p,summary_sha=receipt_object(backing,proof,'results','conclusion.json',512*2**10)
    summary=vocabulary_packet(p,summary_sha)
    if summary['run_id']!=row['run_id'] or summary['source_receipt']!=source['receipt_sha256']:
        raise ValueError('词表统计与归档不符')
    cell=summary['cells'][row['frame']+row['target']]
    study['colorReadout']=dict(run=row['run_id'],receipt=proof['receipt_sha256'],fieldSha=sha,
        evidenceStatus=proof.get('evidence_status'),choices=detail['choices'],baseline=detail['baseline'],
        donorBaseline=donor['baseline'],arms=detail['arms'],worst=cell['worst'],counter=cell['counter'])


def add_dose_calibration(backing, entry, source, question, scored, model, readouts, study, selection):
    analysis=backing.get(entry['analysisRun'])
    proof=analysis.get('receipt') or {}
    plan=analysis['plan']
    rules=plan['analysis']['selection']
    if (analysis['state']!='completed' or analysis['archive_state']!='server_verified'
            or plan['analysis']['method_version']!='b39-common-bf16-dose.v1'
            or plan['acquisition']['model_snapshot']!=entry['snapshot'] or rules['parent']!=entry['run']
            or rules['receipt']!=source['receipt_sha256'] or proof.get('run_id')!=entry['analysisRun']
            or proof.get('plan_sha256')!=digest(plan) or rules['units']!=study['units']):
        raise ValueError('剂量分析与原生归档不匹配')
    summary_path,_=receipt_object(backing,proof,'results','conclusion.json',512*2**10)
    summary=json.loads(summary_path.read_bytes())
    seal_path,seal_sha=receipt_object(backing,proof,'derived','geometry-seal.json',LIMIT)
    seal=json.loads(seal_path.read_bytes())
    case=question['case_id']
    locked=seal['rows'][case]
    path,_=receipt_object(backing,proof,'case_results','case_results.jsonl',LIMIT)
    result=rows(path,'case_id',True)[case]
    pos=question['token']['read']
    token=question['token']['ids'][pos]
    if (summary['run_id']!=entry['analysisRun'] or summary['seal']!=seal_sha or result['run_id']!=summary['run_id']
            or any(result.get(k)!=v for k,v in locked.items()) or result['source_run']!=entry['run']
            or result['target']!=study['expected'] or result['position']!=pos or result['token_id']!=token
            or result['family_id']!=question['family_id'] or result['source_row']!=scored['native_row']):
        raise ValueError('几何冻结与逐题剂量记录不一致')
    panel=summary['summary'][result['target']]
    study['calibration']={k:result.get(k) for k in ('edit_dose','control_dose','edit_cos','control_cos','missing','score_missing','crossed')}
    study['calibration'].update(count=panel['total'],passed=panel['passed'],receipt=proof['receipt_sha256'],
                                replay=summary['native_check']['passed'])
    if result['missing']:
        return
    filename=result['vector_file']
    path,sha=receipt_object(backing,proof,'native_field',filename,LIMIT)
    raw=arrays(path,sha)
    i=result['source_row']
    ids=raw['case_ids'].tolist()
    if seal['files'].get(filename)!=sha or len(ids)!=4 or len(set(ids))!=4 or ids[i]!=case or ids[i^2]!=result['partner']:
        raise ValueError('共同写入与读出背景不匹配')
    for key,label,idx in [('matched_own','本题构造写入',i),('matched_other','另一问法构造写入',i^2),
                          ('matched_control','本题构造旋转对照',i)]:
        kind='control' if key=='matched_control' else 'edit'
        vector=raw[f'{kind}_{idx}']
        if vector.shape!=(model['d_model'],) or vector.dtype.str!='<f4':
            raise ValueError('构造写入维数不匹配')
        data=field(sha,{'residual_intervention':vector if selection==(key,39) else None})
        readouts.append(dict(key=key,label=label,position=pos,tokenId=token,blocks={'39':data}))


def add_unit_cancellation(backing, entry, source, question, scored, model, readouts, study, selection):
    analysis = backing.get(entry['analysisRun'])
    plan, proof = analysis['plan'], analysis.get('receipt') or {}
    rules = plan['analysis']['selection']
    if (analysis['state'] != 'completed' or analysis['archive_state'] != 'server_verified'
            or proof.get('plan_sha256') != digest(plan) or proof.get('run_id') != entry['analysisRun']
            or rules['parent'] != entry['run'] or rules['receipt'] != source['receipt_sha256']
            or plan['acquisition']['model_snapshot'] != entry['snapshot'] or rules['units'] != study['units']):
        raise ValueError('单元分析和原采集的身份不同')
    path, case_sha = receipt_object(backing, proof, 'case_results', 'case_results.jsonl', LIMIT)
    result = rows(path, 'case_id', True)[question['case_id']]
    summary_path, _ = receipt_object(backing, proof, 'results', 'conclusion.json', 512 * 2**10)
    summary = json.loads(summary_path.read_bytes())
    pos = question['token']['read']
    token = question['token']['ids'][pos]
    if (result['run_id'] != entry['analysisRun'] or summary['run_id'] != result['run_id']
            or result['source_run'] != entry['run'] or result['family_id'] != question['family_id']
            or result['frame'] != question['frame'] or result['target'] != study['expected']
            or result['source_row'] != scored['native_row'] or result['source_file'] != scored['native_file']
            or result['position'] != pos or result['token_id'] != token
            or any(abs(result['arms'][arm]['margin_loss'] - scored['effects'][arm]['native']) > 1e-5
                   for arm in ('G', 'U', 'GU'))):
        raise ValueError('单元分解与原生观测未对齐')
    path, sha = receipt_object(backing, proof, 'native_field', 'columns.npz', LIMIT)
    saved = arrays(path, sha)
    columns = saved['columns']
    if (summary['columns_sha'] != sha or saved['units'].tolist() != study['units']
            or columns.shape != (model['d_model'], len(study['units'])) or columns.dtype.str != '<f4'):
        raise ValueError('输出投影列身份不符')
    cell = summary['summary']['cells'][result['frame'] + result['target']]
    study['unitCancellation'] = {k:result[k] for k in ('arm', 'cancel', 'drive', 'leader', 'dominance', 'ratio', 'terms', 'pass_case')}
    study['unitCancellation'].update(receipt=proof['receipt_sha256'], analysisRun=proof['run_id'],
                                    evidenceStatus=proof.get('evidence_status'), worst=cell['worst_case'])
    if entry['location']['index'] in study['units']:
        study['receiver']['index'] = entry['location']['index']
    for arm, label in [('G','单换门'), ('U','单换值'), ('I','门值交互'), ('GU','联合变化')]:
        key = 'project_' + arm
        term = np.asarray(result['terms'][arm], dtype=np.float64)
        if term.shape != (len(study['units']),) or not np.isfinite(term).all():
            raise ValueError('逐单元系数不完整')
        vector = (columns.astype(np.float64) @ term).astype(np.float32) if selection == (key,39) else None
        data = field(sha, {'residual_intervention':vector})
        data.update(caseResultsSha256=case_sha, analysisReceipt=proof['receipt_sha256'], derivation='continuous_projection')
        readouts.append(dict(key=key, label='计算投影 · '+label, position=pos, tokenId=token, blocks={'39':data}))


def branch_source_fields(backing, plan, receipt, model, question, scored, summary, selection):
    case = question['case_id']
    if not scored.get('source_file'):
        raise FileNotFoundError(scored.get('missing') or '本题没有原生分支数据')
    pos = question['token']['read']
    token = question['token']['ids'][-1]
    unit = plan['analysis']['selection']['unit']
    block = plan['analysis']['selection']['block']
    if (plan['acquisition']['capture']['layers'] != [block] or (block,unit) != (39,16269)
            or plan['acquisition']['model_snapshot'] != model['model_snapshot']
            or not (block < model['n_layers'] and unit < model['d_ff'])
            or pos != len(question['token']['ids'])-1 or (pos,token) != (scored['position'],scored['token_id'])
            or scored['input'] != question['prompt'] or scored['target'] != question['expected']
            or scored['family_id'] != question['family_id'] or scored['frame'] != question['frame']
            or receipt['run_id'] != scored['run_id']):
        raise ValueError('本题、读出位置或分支来源的冻结身份不符')
    name = scored['source_file']
    path,sha = receipt_object(backing, receipt, 'native_field', name, LIMIT)
    source = arrays(path,sha)
    i = scored['native_row']
    ids = source['case_ids'].tolist()
    if (not 0 <= i < 4 or len(ids) != 4 or len(set(ids)) != 4 or ids[i] != case
            or source['gua'].shape != (4,3) or not np.array_equal(source['gua'][i],scored['gua'])
            or np.argmax(source['logits'][i]) != scored['actual_token_id']):
        raise ValueError('本题自然原值与归档不一致')
    def row(key,label,values):
        return dict(key=key,label=label,tokenId=token,position=pos,blocks={str(block):values})
    out = [row('clean','原生单元',field(sha,{k:source['gua'][i,j:j+1] if selection==('clean',block) else None
                                         for j,k in enumerate(MLP_FIELDS)},[unit]))]
    peaks = {}
    def vector(key,label,matrix,array_sha):
        if matrix.shape != (4,model['d_model']) or matrix.dtype != np.dtype('<f4'):
            raise ValueError('分支原场宽度或精度不符')
        v = matrix[i]
        peaks[key] = int(np.argmax(np.abs(v)))
        out.append(row(key,label,field(array_sha,{'branch_residual':v if selection==(key,block) else None})))
    for key,label in [('x','入块残差'),('a','注意力输出'),('post','相加后残差'),('final','出块残差')]:
        vector(key,label,source[key],sha)
    pair = scored.get('pair')
    cell = summary['cells'].get(scored['frame']+' '+pair['kind'],{}) if pair else {}
    if scored.get('write_file'):
        name_edit = scored['write_file']
        if name_edit != name.replace('source-','branch-',1) or scored['donor'] != ids[i^2]:
            raise ValueError('配对供体或分支分片不符')
        path,edited_sha = receipt_object(backing,receipt,'native_field',name_edit,LIMIT)
        edited = arrays(path,edited_sha)
        if edited['case_ids'].tolist() != ids or (pair and {pair['blue'],pair['yellow']} != {case,scored['donor']}):
            raise ValueError('分支操作绑定到错误原题')
        for branch,label in [('x','入块'),('a','注意力')]:
            arm = scored['effects'][branch]
            for key,title,dose in [(branch,'交换','dose'),('control_'+branch,'旋转对照','control_dose')]:
                if not np.isclose(np.linalg.norm(edited[key][i]),arm[dose],rtol=1e-5):
                    raise ValueError('分支实际改变量与记录剂量不符')
                vector('edit_'+key,label+title+'位移',edited[key],edited_sha)
    return out,sha,dict(branchSources=True,receiver=dict(layer=block+1,module='mlp',index=unit),peaks=peaks,
        expected=scored['target'],rival=scored['rival'],actual=scored['free_text'],frame=scored['frame'],
        effects=scored['effects'],pair=pair,donor=scored.get('donor'),cell=cell,clean=scored['clean'],
        freeCorrect=scored['free_correct'],ended=scored['free_ended'],
        wordingGate=summary['behavior'].get(scored['frame']+' '+scored['palette'],{}).get('passed'),
        missing=scored.get('missing'),units=[unit])


def read_study_case(backing, record, entry, model, selection=None, case_id=''):
    plan, receipt = record['plan'], record['receipt']
    method = plan['analysis']['method_version']
    if method not in METHODS or receipt['plan_sha256'] != digest(plan) or receipt['run_id'] != entry['run']:
        raise ValueError('研究回放的方法、运行或冻结方案不符')
    source = method != 'scope_binding_relay.v1'
    case_key = 'case_id' if source else 'id'
    prompt_path, sha = receipt_object(backing, receipt, 'questions', 'questions.jsonl' if source else 'questions.json', LIMIT)
    if sha != plan['dataset']['questions_file_sha256']:
        raise ValueError('题目文件与冻结版本不符')
    results_path, _ = receipt_object(backing, receipt, 'case_results', 'case_results.jsonl', LIMIT)
    conclusion_path, _ = receipt_object(backing, receipt, 'results', 'conclusion.json', 512*2**10)
    questions, results = rows(prompt_path, case_key, source), rows(results_path, case_key, True)
    case = case_id or entry['caseId']
    if case not in questions or case not in results:
        raise FileNotFoundError('本题没有实测原场')
    question, scored = questions[case], results[case]
    summary = json.loads(conclusion_path.read_bytes())
    if summary['run_id'] != entry['run']:
        raise ValueError('结论与回放运行不符')
    reader = {LATE_MLP:late_fields, B39_BOUNDARY:boundary_fields, COLOR_CROSS:cross_color_fields,
              WRITE_READ:write_read_fields,SINGLE_TRANSFER:single_transfer_fields,GREEN_ANCHOR:single_transfer_fields,
              BRANCH_SOURCES:branch_source_fields}.get(method,color_fields if source else relay_fields)
    readouts, array_sha, study = reader(backing, plan, receipt, model, question, scored, summary, selection)
    if method==BRANCH_SOURCES and entry.get('analysisRun'):
        matched={**scored,'native_file':scored['source_file']}
        _,proof,_,audited=green_analysis(backing,entry,receipt,question,matched,study,'b39-color-prefix-format.v1')
        if (audited['output']!=scored['free_text'] or audited['free_token_ids']!=scored['free_token_ids']
                or audited['correct']!=scored['free_correct'] or audited['ended']!=scored['free_ended']):
            raise ValueError('六步输出与母运行的自由生成不一致')
        study['formatAudit']={k:audited[k] for k in ('category','step','first_color','ended','free_token_ids')}
        study['formatAudit']['receipt']=proof['receipt_sha256']
    if method == COLOR_CROSS:
        details_path, details_sha = receipt_object(backing, receipt, 'derived', 'specificity.json', LIMIT)
        contrasts = cross_color_contrasts(details_path, details_sha)
        frames = plan['analysis']['selection']['frames']
        ordered_pair = scored['target'] + scored['rival']
        study['comparison'] = {site:{f:contrasts[site]['cells'][f+ordered_pair] for f in frames}
                               for site in study['sites']}
        # Example links are scoped to the current color pair and wording. All rows remain available.
        peers = [r for r in results.values() if r['palette']==question['palette'] and r['split']==question['split']]
        study['wrongAnswer'] = next((r['case_id'] for r in peers if not r['free_correct']),None)
        examples = {}
        if (study['numeric'] or {}).get('passed'):
            for r in peers:
                for name,arm in r['effects'].items():
                    if arm['matched'] and arm['edit']>arm['control'] and name not in examples:
                        examples[name]=r['case_id']
        study['oppositeEffect']=examples
    if method == BYPASS:
        preferred = entry['location']
        receiver = study['receiver']
        if (preferred['module']=='mlp' and preferred['layer']==receiver['layer']
                and preferred['index'] in plan['analysis']['selection']['candidate']):
            receiver['index'] = preferred['index']
    available = [key for key in results if key in questions and
                 (method != BYPASS or f"{questions[key]['split']}-{questions[key]['contrast']}" in results[key])
                 and (method!=LATE_MLP or questions[key]['study_split'] in results[key])
                 and (method!=B39_BOUNDARY or 'native_row' in results[key])
                 and (method!=BRANCH_SOURCES or results[key].get('source_file'))]
    study.update({'cases': available, 'method': method,
                  'evidenceStatus': receipt.get('evidence_status'), 'phase': entry.get('phase')})
    if method==COLOR_CROSS and entry.get('analysisRun'):
        derived_method=backing.get(entry['analysisRun'])['plan']['analysis']['method_version']
        if derived_method=='b39-cross-role-native.v1':
            cross_role_comparison(backing,entry,receipt,question,scored,study)
        elif derived_method=='b39-blue-yellow-product.v1':
            product_comparison(backing,entry,receipt,case,study)
        else:
            raise ValueError('当前版本无法回放该四色二次分析')
    if method==SINGLE_TRANSFER and entry.get('analysisRun'):
        add_color_readout(backing,entry,receipt,question,scored,study)
    if method==GREEN_ANCHOR and entry.get('analysisRun'):
        derived_method=backing.get(entry['analysisRun'])['plan']['analysis']['method_version']
        if derived_method=='b39-gate-input-coordinates.v1':
            add_green_input_coordinates(backing,entry,receipt,question,scored,study,readouts,selection,model)
        else:
            add_green_dose_audit(backing,entry,receipt,question,scored,study)
    if method==WRITE_READ and entry.get('analysisRun'):
        derived_method=backing.get(entry['analysisRun'])['plan']['analysis']['method_version']
        enrich={'b39-common-bf16-dose.v1':add_dose_calibration,
                'b39-native-gu-cancellation.v1':add_unit_cancellation}.get(derived_method)
        if enrich is None:
            raise ValueError('当前版本无法回放该二次分析')
        enrich(backing,entry,receipt,question,scored,model,readouts,study,selection)
    return {'kind': 'real', 'snapshot': entry['snapshot'], 'run': entry['run'], 'caseId': case,
            'generationStep': 0, 'text': question['prompt'], 'defaultRow': readouts[0]['key'],
            'rows': readouts, 'receiptSha256': receipt['receipt_sha256'], 'arraySha256': array_sha, 'study': study}
