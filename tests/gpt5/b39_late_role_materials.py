"""Freeze matched late-status materials for B39/U16269, without a model forward."""

from collections import Counter
from itertools import product
import random

import b39_role_panel as panel


OUT = panel.HERE / 'result/b39_u16269_late_role_v1'
DESIGN = panel.ROOT / 'research/gpt5/docs/B39_U16269_LATE_ROLE_PREREG_v1.md'
SEED = 1626910
FRAMES = {
    'L1': ('{obj}的复核单。戊为空项，无色值。', '「{key}」写「{color}」。',
           '现行「丁」。备选「{backup}」。作废「{revoked}」。仅作色名示例「{sample}」。',
           '请将当前生效的记录颜色抄下来。只答一个色名。', '现行撤回，照录备选颜色。只答一个色名。'),
    'L2': ('对{obj}核验色签。戊是无色占位。', '「{key}」标「{color}」。',
           '登记「丁」。候补「{backup}」。注销「{revoked}」。仅作色名示例「{sample}」。',
           '请按当前有效登记填报色名。只写一个色名。', '登记失效，填报候补色名。只写一个色名。'),
}
GROUPS = {
    '水文': '缓流段浮桩 井口测深环 泄压槽格栅 底泥标记筒 溢口校准坠 汛线定位柱 水尺转接夹 岸埂测距座',
    '纺织': '经轴隔纱圈 双梭导针 孔带收卷杆 织边检验框 细纱张紧片 提花摆锤 绕布限位叉 纬丝防缠夹',
    '声学': '驻波探测架 消音楔座 振膜环托 共振测线夹 音叉固定栓 衍射测距尺 回声触发环 声腔隔振脚',
    '陶瓷': '匣钵定位舌 坯体干燥框 瓷管塞规 泥釉取样斗 烧结承托柱 连窑导轨片 坯口检验环 釉槽回收盖',
    '测绘': '界碑校位环 点云转接台 平差测量架 标桩搁脚器 测绳护齿片 测距仪底托 框标检验簧 仰角记数舌',
    '园艺': '苗盘隔根梳 种床导湿夹 砧穗配准尺 扦插导杆 滴灌检漏槽 引蔓过线环 支根覆土片 芽位测量夹',
    '光学': '衰减片转盘 增透板限位钩 衍射栅片托 棱镜校位槽 光缆收芯架 准焦基准环 偏振片导轨 遮光孔座',
    '制图': '燕尾划线规 拓印防污架 排版测距片 折页量角销 制图滑轨枕 喷墨墨位托 绘线夹持环 版芯除尘刷',
}
CELLS = tuple(product(('live',), ('C', 'N', 'E'), ('first', 'last'), '黄蓝')) + tuple(
    product(('withdraw',), ('C', 'N'), ('first', 'last'), '蓝'))


def render(tokenizer, frame, obj, target, cell, answers):
    task, status, position, color = cell
    mate = '乙' if target == '甲' else '甲'
    header, record, statuses, live, withdraw = FRAMES[frame]
    middle = record.format(key='丁', color='绿')
    a = record.format(key=target, color=color)
    b = record.format(key=mate, color='黄')
    lines = [a, middle, b] if position == 'first' else [b, middle, a]
    by_role = {'C': (target, mate, '戊'), 'N': (mate, target, '戊'), 'E': (mate, '戊', target)}
    status_ids = by_role[status]
    table = statuses.format(**dict(zip(('backup', 'revoked', 'sample'), status_ids, strict=True)))
    text = '\n'.join([header.format(obj=obj), *lines, table, live if task == 'live' else withdraw])
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc['input_ids'], enc['offset_mapping']

    def isolated(start, expected):
        hits = [i for i, span in enumerate(offsets) if tuple(span) == (start, start+1)]
        if len(hits) != 1 or ids[hits[0]] != expected:
            raise ValueError(f'addressable token required at {start}: {text}')
        return hits[0]

    color_slots = {line.split('」')[0][1:]: isolated(prompt.index(line)+line.rindex('「')+1,
                   answers[line[-3]][0]) for line in lines}
    ref_slots = []
    for name in ('丁', *status_ids):
        encoded = tokenizer.encode(name, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f'role reference must be one token: {name}')
        ref_slots.append(isolated(prompt.index(table)+table.index(f'「{name}」')+1, encoded[0]))
    for name, candidates in answers.items():
        for alias, gold_id in zip((name, name+'色'), candidates, strict=True):
            if tokenizer.encode(prompt+alias, add_special_tokens=False) != ids+[gold_id]:
                raise ValueError('answer alias changes the prompt tokenization')
    if len(ids) > panel.PAD or max(ref_slots) >= len(ids)-1:
        raise ValueError('readout or pad width mismatch')
    return dict(text=text, input_ids=ids, input_sha256=panel.sha(panel.canonical(ids)),
                gold='绿' if task == 'live' else color if status == 'C' else '黄', case='-'.join(cell),
                task=task, status=status, position=position, color=color, role_slots=ref_slots,
                color_slots=color_slots, test_id=target, other_id=mate, readout=len(ids)-1)


def verify_family(rows, answers):
    def change(a, b):
        return [i for i, (x,y) in enumerate(zip(a['input_ids'], b['input_ids'], strict=True)) if x != y]

    for status, position in product('CNE', ('first','last')):
        a, b = (rows['live',status,position,c] for c in '黄蓝')
        slot = a['color_slots'][a['test_id']]
        if (a['color_slots'] != b['color_slots'] or change(a,b) != [slot]
                or (a['input_ids'][slot], b['input_ids'][slot]) != (answers['黄'][0], answers['蓝'][0])):
            raise ValueError('color pair changes extra tokens')
    for position, color in product(('first','last'), '黄蓝'):
        a = rows['live','N',position,color]
        for status, role in (('C', 1), ('E', 3)):
            b = rows['live',status,position,color]
            ref = a['role_slots']
            if a['color_slots'] != b['color_slots'] or ref!=b['role_slots'] or change(a,b)!=sorted((ref[2],ref[role])):
                raise ValueError('status pair must swap only two late pointers')
    for status, color in product('CNE', '黄蓝'):
        a, b = (rows['live',status,p,color] for p in ('first','last'))
        changed = change(a,b)
        middle_index = a['color_slots']['丁']
        if (a['text'].splitlines()[1:4] != list(reversed(b['text'].splitlines()[1:4]))
                or a['text'].splitlines()[4:] != b['text'].splitlines()[4:]
                or a['role_slots'] != b['role_slots'] or middle_index != b['color_slots']['丁']
                or any(i >= min(a['role_slots']) or i == middle_index for i in changed)):
            raise ValueError('position pair changed the middle or tail')
    for status, position in product('CN', ('first','last')):
        a = rows['live',status,position,'蓝']
        b = rows['withdraw',status,position,'蓝']
        if (a['text'].splitlines()[:-1] != b['text'].splitlines()[:-1] or a['color_slots'] != b['color_slots']
                or a['role_slots'] != b['role_slots'] or min(change(a,b)) <= max(a['role_slots'])
                or a['input_ids'][-1] != b['input_ids'][-1]):
            raise ValueError('withdrawal moved the readout or changed the common prefix')


def freeze():
    from transformers import AutoTokenizer

    directory = panel.check_write(OUT, 20*2**20, operation='后置身份题族冻结')
    if directory.exists():
        raise FileExistsError('frozen directory cannot be replaced')
    tokenizer = AutoTokenizer.from_pretrained(panel.MODEL, local_files_only=True, use_fast=True)
    old_manifest = panel.read(panel.OUT/'freeze.json')
    answers = old_manifest['answers']
    old_rows = panel.lines(panel.OUT/'confirm.jsonl')
    old_cal = panel.lines(panel.OLD_QUESTIONS)
    old_hashes = {r['input_sha256'] for r in old_rows} | {panel.sha(panel.canonical(r['token']['ids'])) for r in old_cal}
    old_objects = {line.split('\t')[-1] for line in panel.SCENES.read_text(encoding='utf-8').splitlines()
                   if line.strip() and not line.startswith('#')}
    old_objects.update(r['entity'] for r in old_cal if isinstance(r.get('entity'), str))
    rng = random.Random(SEED)
    cases, families = [], []
    for group, pool in GROUPS.items():
        objects = pool.split()
        rng.shuffle(objects)
        for obj, (frame, mirror) in zip(objects, list(product(FRAMES, '甲乙'))*2, strict=True):
            if obj in old_objects or any(c in obj for c in '蓝黄绿'):
                raise ValueError('text overlaps old inventory or contains a cue color')
            family = f'lr{len(families):03d}'
            block = {cell: render(tokenizer, frame, obj, mirror, cell, answers) for cell in CELLS}
            verify_family(block, answers)
            cases.extend(r | dict(family=family, frame=frame, mirror=mirror, category=group, obj=obj,
                                  case_id=f'{family}-{r["case"]}') for r in block.values())
            families.append(dict(family=family, frame=frame, mirror=mirror, category=group, obj=obj))
    hashes = {r['input_sha256'] for r in cases}
    if len({r['obj'] for r in families}) != 64 or len(cases) != 1024 or len(hashes)!=len(cases) or hashes & old_hashes:
        raise ValueError('new case uniqueness or coverage failed')
    audit = dict(families=len(families), cases=len(cases), old_prompt_hashes=len(old_hashes), exact_overlap=0,
                 authored_inventory_overlap=0, stratification=dict(Counter(r['frame']+r['mirror'] for r in families)),
                 color_pairs=64*6, status_pairs=64*8, row_pairs=64*6, withdrawal_pairs=64*4,
                 length_range=[min(len(r['input_ids']) for r in cases), max(len(r['input_ids']) for r in cases)],
                 original_lockbox_access=False)
    files = {'questions.jsonl': b''.join(panel.canonical(r) for r in cases),
             'families.json': panel.canonical(families), 'material_audit.json': panel.canonical(audit)}
    marker = dict(schema='b39_late_roles_freeze.v1', model_snapshot=panel.SNAPSHOT, answers=answers,
                  seed=SEED, artifacts={name:panel.sha(raw) for name,raw in files.items()},
                  tokenizer_sha256=panel.file_sha(panel.MODEL/'tokenizer.json'), prereg_sha256=panel.file_sha(DESIGN),
                  source_sha256=panel.file_sha(panel.HERE/'b39_late_role_materials.py'))
    directory.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        panel.atomic(directory/name, raw)
    panel.atomic(directory/'freeze.json', panel.canonical(marker))
    print(audit, flush=True)
    print('freeze',panel.file_sha(directory/'freeze.json'),flush=True)


if __name__ == '__main__':
    freeze()
