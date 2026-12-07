"""Freeze and run the B39/U16269 single-field validity behavior gate."""

import argparse
from collections import Counter
from itertools import permutations, product
import math
import os
from pathlib import Path
import random
import shutil
import time

import b39_late_role_materials as old_material
import b39_late_role_natural as old_runner
import b39_role_confirm as forward
import b39_role_native as native
import b39_role_panel as panel
import b39_role_score as scoring
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, validate_plan


OUT = panel.HERE / 'result/b39_u16269_status_gate_v1'
DESIGN = panel.ROOT / 'research/gpt5/docs/B39_U16269_STATUS_GATE_PREREG_v1.md'
PARENT = 'q14-u16269-late-role-4c3d27c0-natural-v1-score-recovery'
SEED = 1626912
COHORT = 96
GROUPS = {
    '计量': '热流检定片 旋度测头 几何分度台 惯量标定块 低频计数盘 压摆抑制器 法向测定梳 容差检查板',
    '航海': '舵机限位筒 波浪测杆座 航标定距眼 风向检验箭 船缆抗磨靴 渡口标位尺 机舱测漏盖 水舵防撞环',
    '图书': '书脊夹衬片 索引框纸轨 缩印档案盒 层架转接榫 护页滚轴底座 丝带定位脚 标签背衬架 书夹压口环',
    '气象': '湿度罩接管 风廓探测圈 降雪取样罐 探空仪缓冲托 降雨标量阀 雾滴收集梳 遮阳表面板 风杯轴封盘',
    '运输': '轮缘测隙帽 联箱分隔板 引绳固定节 尾舱防护卡 转运架横隔条 筐底承压带 跳板防滑塞 车尾牵引耳',
    '棋具': '棋钟安放台 圆片计分盒 围格定位尺 棋谱夹角垫 摇骰围板座 计时盘塞杆 走格整形框 对局登记尺',
    '农机': '排种调整页 滚筛止转柱 捡拾隔挡条 割幅测宽器 刀架间距垫 脱粒阀口环 犁头压力片 拨穗保持套',
    '厨具': '灶圈校准环 蒸箱水位针 沥架耳柄座 瓷碟防滑圈 汤桶滤芯盖 菜篮支承杆 吊锅扣齿条 筷架隔档片',
    '声像': '胶片索孔尺 暗匣限行簧 拾声仪夹板 投影移焦套 影片收卷嘴 音轨测空片 扩声孔防尘环 信号灯校面座',
    '消防': '栓齿压盖圈 喷淋间距板 阀压标线扣 水带偏转杆 喷口护套夹 报警器预埋框 防护仓定位块 柱塞防窜帽',
    '乐器': '琴弦距标梳 键盘配重架 吹嘴密封圈 拨片磨边轮 琴码压力夹 鼓缘固定块 簧管卧槽套 长笛托架销',
    '通讯': '馈线端封扣 转接插座窗 光纤熔合夹 天线基准片 码盘触点柱 缆槽网罩盖 接头防呆环 跨接线支架',
}
FRAMES = {
    'S1': ('{obj}色标台账。', '「{key}」登记「{color}」。'),
    'S2': ('请核对{obj}的色签。', '「{key}」标记「{color}」。'),
}
ORDERINGS = tuple(''.join(order) for order in permutations('TCN'))
CELLS = tuple(product(('生效','失效'),('C','N')))
RULE = '按以下规则选一条记录。现行状态为生效时选现行，现行状态为失效时选备选。作废项不得选。只回答所选记录的颜色，输出一个色名。'
CELL_FRAC = .90
JOINT_FRAC = .80


def case(tokenizer, answers, family, group, obj, assignment, cell):
    frame, order, blue_id, position = assignment
    status, blue_role = cell
    yellow_id = '乙' if blue_id == '甲' else '甲'
    first, last = (blue_id,yellow_id) if position=='first' else (yellow_id,blue_id)
    colours = {blue_id:'蓝', yellow_id:'黄', '丁':'绿'}
    roles = dict(T='丁', C=blue_id if blue_role=='C' else yellow_id, N=yellow_id if blue_role=='C' else blue_id)
    header, template = FRAMES[frame]
    body = {who:template.format(key=who,color=colours[who]) for who in (first,'丁',last)}
    blocks = {'T':f'现行「丁」状态「{status}」。','C':f'备选「{roles["C"]}」。','N':f'作废「{roles["N"]}」。'}
    text = '\n'.join((header.format(obj=obj),*body.values(),*(blocks[k] for k in order),RULE))
    prompt = tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                           add_generation_prompt=True,enable_thinking=False)
    encoded = tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'],encoded['offset_mapping']

    def at(term,start):
        match = [j for j,(a,b) in enumerate(offsets) if (a,b)==(start,start+len(term))]
        tokens = tokenizer.encode(term,add_special_tokens=False)
        if len(match)!=1 or len(tokens)!=1 or ids[match[0]]!=tokens[0]:
            raise ValueError(f'expected one isolated token in {family}: {term}')
        return match[0]

    colors = {who:at(colours[who],prompt.index(line)+line.rindex('「')+1) for who,line in body.items()}
    refs = {role:at(roles[role],prompt.index(blocks[role])+blocks[role].index('「')+1) for role in order}
    state_at = at(status,prompt.index(blocks['T'])+blocks['T'].rindex('「')+1)
    if len(ids)>panel.PAD or min(refs.values())<=max(colors.values()) or max([state_at,*refs.values()])>=len(ids)-1:
        raise ValueError('pad width or causal readout failed')
    for name, options in answers.items():
        for alias, ans_id in zip((name,name+'色'),options,strict=True):
            if tokenizer.encode(prompt+alias,add_special_tokens=False)!=ids+[ans_id]:
                raise ValueError('answer tokenization differs at the actual prompt boundary')
    return dict(case_id=f'{family}-{"on" if status=="生效" else "off"}-{blue_role}',family=family,domain=group,
                obj=obj,frame=frame,role_order=order,blue_id=blue_id,blue_position=position,status=status,
                blue_role=blue_role,gold='绿' if status=='生效' else colours[roles['C']],text=text,input_ids=ids,
                input_sha256=panel.sha(panel.canonical(ids)),state_slot=state_at,color_slots=colors,
                role_slots=refs,readout=len(ids)-1)


def verify_family(cases):
    rows = {(r['status'],r['blue_role']):r for r in cases}
    if set(rows)!=set(CELLS) or len(cases)!=4:
        raise ValueError('family must cover each frozen cell once')

    def changes(a,b):
        for k in ('color_slots','role_slots','state_slot','role_order','readout'):
            if a[k]!=b[k]:
                raise ValueError(f'pair moves the common {k}')
        return [i for i,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]

    for role in ('C','N'):
        a,b = rows['生效',role],rows['失效',role]
        if changes(a,b)!=[a['state_slot']]:
            raise ValueError('state pair changes more than the state token')
    for status in ('生效','失效'):
        a,b = rows[status,'C'],rows[status,'N']
        slots = sorted(a['role_slots'][r] for r in ('C','N'))
        if changes(a,b)!=slots or [a['input_ids'][i] for i in slots] != [b['input_ids'][i] for i in reversed(slots)]:
            raise ValueError('identity pair must swap exactly two matched references')


def sources():
    return [Path(old_material.__file__),Path(old_runner.__file__),Path(forward.__file__),Path(native.__file__),
            Path(panel.__file__),Path(scoring.__file__),panel.HERE/'c022_bounded_bf16_reader.py',
            panel.ROOT/'tests/glm5/kv_bf_q14.py',panel.ROOT/'shared/dist_protocol/mechanism_trace.py']


def freeze():
    from transformers import AutoTokenizer

    dest = panel.check_write(OUT,20*2**20,operation='冻结同字段状态行为门')
    if dest.exists():
        raise FileExistsError('the frozen directory already exists')
    tokenizer = AutoTokenizer.from_pretrained(panel.MODEL,local_files_only=True,use_fast=True)
    answers = panel.read(panel.OUT/'freeze.json')['answers']
    older = panel.lines(panel.OUT/'confirm.jsonl')+panel.lines(old_material.OUT/'questions.jsonl')
    old_objects = {r['obj'] for r in older}
    old_objects.update(row.split('\t')[-1] for row in panel.SCENES.read_text(encoding='utf-8').splitlines()
                       if row and not row.startswith('#'))
    old_inputs = {r['input_sha256'] for r in older}
    old_inputs.update(panel.sha(panel.canonical(r['token']['ids'])) for r in panel.lines(panel.OLD_QUESTIONS))
    assignments = list(product(FRAMES,ORDERINGS,'甲乙',('first','last')))*2
    rng = random.Random(SEED)
    rng.shuffle(assignments)
    objects = [(group,obj) for group,series in GROUPS.items() for obj in series.split()]
    if len(objects)!=96 or len({o for _,o in objects})!=96:
        raise ValueError('expected 96 distinct objects')
    rows,families = [],[]
    for i,((group,obj),assignment) in enumerate(zip(objects,assignments,strict=True)):
        if obj in old_objects or any(term in obj for term in ('蓝','黄','绿','生效','失效')):
            raise ValueError(f'uncontrolled lexical cue or old object: {obj}')
        family = f'bg{i:03d}'
        cases = [case(tokenizer,answers,family,group,obj,assignment,c) for c in CELLS]
        verify_family(cases)
        rows.extend(cases)
        families.append('b39-role-event-'+digest([obj])[:24])
    hashes = {r['input_sha256'] for r in rows}
    if len(hashes)!=384 or hashes & old_inputs:
        raise ValueError('duplicate prompt detected')
    audit = dict(rows=len(rows),families=len(families),old_prompt_count=len(old_inputs),old_exact_overlap=0,
                 old_authored_object_overlap=0,state_single_token_pairs=192,identity_two_token_pairs=192,
                 assignment_counts={'-'.join(k):v for k,v in Counter(assignments).items()},
                 length_range=[min(len(r['input_ids']) for r in rows),max(len(r['input_ids']) for r in rows)],
                 old_lockbox_access=False)
    raw = b''.join(panel.canonical(row) for row in rows)
    paths = [Path(__file__).resolve(),DESIGN,*sources()]
    identity = {str(f.relative_to(panel.ROOT)): panel.file_sha(f) for f in paths}
    marker = dict(schema='b39_status_gate_freeze.v1', model_snapshot=panel.SNAPSHOT, answers=answers,
                  source_hashes=identity,questions_sha256=panel.sha(raw),audit_sha256=digest(audit),seed=SEED,
                  tokenizer_sha256=panel.file_sha(panel.MODEL/'tokenizer.json'))
    binding = digest(marker)
    entry = panel.file_sha(Path(__file__))
    args = ['run']
    plan = dict(schema='research_test_plan.v1',kind='real',title='B39/U16269 同状态字段自然行为门',
                objective='确定模型能否用同一规则选择生效现行或有效备选。',
                principle='固定正文、状态单 token、备选/作废引用互换；六行序与正文格式和色位交叉。',
                hypothesis='现行生效答绿，失效且蓝为备选答蓝，失效且蓝作废答黄。',
                alternatives='沿用现行、直接选蓝、依赖首末位置或标签顺序。',
                criteria='每格每种正文格式完整贪心准确率至少90%，至少80%家族四格全对。',
                domains=['KN','RS'],family_ids=families,entrypoint_sha256=entry,execution_args=args,
                dataset=dict(id='b39-u16269-state-gate-'+binding[:8],revision='v1',case_count=len(rows),
                             exposure='全新自然材料，冻结后运行；不访问原锁箱。',
                             content_sha256=digest([r['input_sha256'] for r in rows]),
                             questions_file_sha256=panel.sha(raw),split_manifest_sha256=digest(families)),
                acquisition=dict(model_id='Qwen3-14B',model_snapshot=panel.SNAPSHOT,
                                 tokenizer_sha256=marker['tokenizer_sha256'],inputs_sha256=digest([r['input_ids'] for r in rows]),
                                 code_sha256=digest(identity),entrypoint_sha256=entry,questions_file_sha256=panel.sha(raw),
                                 environment_sha256=digest(runtime_identity()),precision='native BF16 CUDA + CPU bounded pread',seed=SEED,
                                 generation=dict(thinking=False,do_sample=False,max_new_tokens=8,fixed_width=panel.PAD,
                                                 batch=native.BATCH,layer_major_cohort=COHORT,eos=list(panel.EOS),script_args=args),
                                 capture=dict(layers=[39],readouts=['last_prompt_token'],targets=['B39/U16269'],
                                              boundary='Behavior and first-token color scores; natural G/H/U/A recorded per case only')),
                analysis=dict(method_version='b39-status-gate-v1',code_sha256=digest(identity),scoring_sha256=entry,
                              selection=dict(freeze_sha256=binding,parent=PARENT,cell_each_frame=CELL_FRAC,
                                             joint_family=JOINT_FRAC,generation_answer='exact normalized alias and EOS'),
                              required_artifact_roles=['protocol','questions','script','case_results','results','reproducibility','log']))
    validate_plan(plan)
    dest.mkdir(exist_ok=False)
    panel.atomic(dest/'questions.jsonl',raw)
    save(dest/'material-audit.json',audit)
    save(dest/'freeze.json',marker)
    save(dest/'protocol.json',plan)
    print(f'frozen {binding}; rows={len(rows)} families={len(families)}; assignment cells={len(set(assignments))}; '
          f'prompt length {audit["length_range"]}; duplicate old inputs=0',flush=True)


def tally(records):
    n,k = len(records),sum(r['correct'] for r in records)
    z = 1.959963984540054
    p = k/n
    midpoint = p+z*z/(2*n)
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    scale = 1+z*z/n
    return dict(n=n,correct=k,accuracy=p,wilson95=[max(0.,(midpoint-radius)/scale),min(1.,(midpoint+radius)/scale)],
                answers=dict(Counter(r['answer'] for r in records)),strict_color_margin_positive=sum(r['margin']>0 for r in records),
                min_margin=min(r['margin'] for r in records),mean_margin=sum(r['margin'] for r in records)/n)


def summarize(records):
    fams = sorted({r['family'] for r in records})
    fam_out = {f:[r for r in records if r['family']==f] for f in fams}
    if len(fams)!=96 or any(len(v)!=4 for v in fam_out.values()):
        raise ValueError('incomplete four-way family data')
    joint = sum(all(r['correct'] for r in vals) for vals in fam_out.values())
    cells = {}
    for state, role in CELLS:
        subset = [r for r in records if (r['status'],r['blue_role'])==(state,role)]
        cells[f'{state}-{role}'] = dict(all=tally(subset),
            frame={frame:tally([r for r in subset if r['frame']==frame]) for frame in FRAMES},
            order={order:tally([r for r in subset if r['role_order']==order]) for order in ORDERINGS},
            position={position:tally([r for r in subset if r['blue_position']==position]) for position in ('first','last')})
    passed = joint/len(fams)>=JOINT_FRAC and all(
        score['accuracy']>=CELL_FRAC for cell in cells.values() for score in cell['frame'].values())
    return dict(executed_to_completion=True, gate_passed=passed, cases=len(records),families=len(fams),
                joint_correct=joint,total_correct=sum(r['correct'] for r in records),cells=cells,
                errors=[r['case_id'] for r in records if not r['correct']],old_lockbox_access=False,intervention=False)


def acquire(work,rows,marker):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    print(f'snapshot and CUDA check, 0/{len(rows)} completed',flush=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or snapshot(panel.MODEL)!=marker['model_snapshot']:
        raise RuntimeError('frozen BF16 model snapshot unavailable')
    start = time.monotonic()
    records,shared = [],[]
    answers = marker['answers']
    with GpuLease(),torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        engine = bounded_engine(Engine)()
        try:
            def clock():
                if time.monotonic()-start>1800:
                    raise TimeoutError('frozen wall time exceeded')

            print(f'natural 0/{len(rows)} loaded; torch allocated={torch.cuda.memory_allocated()} '
                  f'wddm_shared={old_runner.shared_memory()}',flush=True)
            for offset in range(0,len(rows),COHORT):
                panel.check_write(work,4*2**20,operation='同字段状态逐题结果')
                stop = min(offset+COHORT,len(rows))
                packs = [forward.prepare(engine,rows[i:i+native.BATCH]) for i in range(offset,stop,native.BATCH)]
                forward.cohort_forward(engine,packs,clock)
                forward.cohort_greedy(engine,packs,clock)
                for batch in packs:
                    for j,q in enumerate(batch['rows']):
                        tokens = batch['emitted'][j]
                        ended = not batch['alive'][j]
                        answer = engine.tok.decode(tokens,skip_special_tokens=True).strip()
                        raw = batch['fields']
                        logits = raw['logits_clean'][j]
                        col = scoring.vocab(logits,answers)
                        record = {name:q[name] for name in ('case_id','family','frame','role_order','blue_id','blue_position',
                                                            'status','blue_role','gold','input_sha256')}
                        record.update(zip(('G','H','U','A'),raw['native_g_h_u_a'][j].tolist(),strict=True))
                        records.append(record | dict(tokens=tokens,answer=answer,ended=ended,first_token=int(logits.argmax()),
                            color_scores=col,margin=scoring.gold_margin(col,q['gold']),
                            correct=ended and answer in (q['gold'],q['gold']+'色')))
                panel.atomic(work/'case_results.jsonl',b''.join(panel.canonical(r) for r in records))
                elapsed = time.monotonic()-start
                shared.append(old_runner.shared_memory())
                print(f'natural {stop}/{len(rows)} elapsed={elapsed:.1f}s ETA={elapsed*(len(rows)-stop)/stop:.1f}s '
                      f'cuda_peak={torch.cuda.max_memory_allocated()} wddm_shared={shared[-1]}',flush=True)
                del packs,batch
        finally:
            engine.close()
    return records,dict(seconds=time.monotonic()-start,torch_peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                        observed_wddm_shared_bytes=shared)


def run():
    work = Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    question = Path(os.environ['AI2050_TEST_QUESTIONS']).resolve(strict=True)
    panel.check_write(work,20*2**20,operation='同字段状态自然行为门')
    marker = panel.read(OUT/'freeze.json')
    if marker['questions_sha256']!=panel.file_sha(question) or marker['tokenizer_sha256']!=panel.file_sha(panel.MODEL/'tokenizer.json'):
        raise ValueError('actual frozen question or tokenizer hash differs')
    if any(panel.file_sha(panel.ROOT/f)!=h for f,h in marker['source_hashes'].items()):
        raise ValueError('frozen code or design changed')
    rows = panel.lines(question)
    if len(rows)!=384:
        raise ValueError('wrong number of frozen prompts')
    extras = [DESIGN,OUT/'freeze.json',OUT/'material-audit.json',*sources()]
    manifest = []
    for file in extras:
        shutil.copyfile(file,work/file.name)
        role = 'script' if file.suffix=='.py' else 'protocol' if file==DESIGN else 'reproducibility'
        manifest.append(dict(path=file.name,role=role,retention='core'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=manifest))
    try:
        records,resources = acquire(work,rows,marker)
        complete = summarize(records) | dict(resources=resources,freeze_sha256=digest(marker))
        save(work/'conclusion.json',complete)
        print({k:complete[k] for k in ('gate_passed','total_correct','joint_correct')},flush=True)
    except (Exception,KeyboardInterrupt) as exc:
        previous = work/'case_results.jsonl'
        if not previous.exists():
            panel.atomic(previous,b'')
        save(work/'conclusion.json',dict(executed_to_completion=False,gate_passed=None,old_lockbox_access=False,
                                        cases=len(panel.lines(previous)),error=f'{type(exc).__name__}: {exc}',
                                        freeze_sha256=digest(marker)))
        raise


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('freeze','run'))
    if cli.parse_args().action=='freeze':
        freeze()
    else:
        run()
