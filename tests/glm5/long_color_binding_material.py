"""Long Chinese inventory pairs for a single contextual color-binding question."""

from collections import Counter
import random


SEED = 30992511
COLORS = ('红', '蓝')
SPLITS = {'pilot': 32, 'discovery': 128, 'confirm': 256, 'heldout_frame': 256}
MIN_TOKENS = {'standard': 480, 'extended': 680}
NOTES = (
    '值班人员交接时，需要在纸质登记册上签名并填写交接时间。',
    '当天使用的搬运车停在东侧过道，班组结束工作后会归还钥匙。',
    '入口处的监控设备已经完成例行检查，巡检人员在值班室取走了记录表。',
    '档案交由主管保管，每份复印件需要按照登记顺序装订。',
    '装运区门口留出足够空间，往来人员可以从侧面的通道经过。',
    '打印设备正在等待保养，纸质单据由隔壁办公室统一处理。',
    '学校团体的参观已经结束，访客离开前在接待处交回证件。',
    '仓库的计量器具配有校准证书，检查完成后由值班人员整理。',
    '夜班将现场照片附在巡查表后，记录保留在内部文件夹。',
    '墙上的时钟已经校时，所有纸质文件使用同一种日期格式。',
    '工具柜需要保持关闭，保洁人员在周末结束前检查柜门。',
    '卸货平台暂停对外开放，司机可以在门岗登记后等待通知。',
    '电梯检修安排在下一班，工作人员从走廊尽头的楼梯通行。',
    '维修申请已经交给值班主管，记录上还留有一个空白签字栏。',
    '各组应在月底前归还借用的设备，管理人员将根据收据核对。',
    '这份表单与财务收据分开保管，旧纸张被移到档案室外的柜子。',
    '进出人员须遵循门岗安排，当班记录结束后统一上交。',
    '通信设备的备件放在后勤柜，借用人员填写领用登记。',
    '上一班对门锁进行了检查，测试过程已经由两名员工见证。',
    '库内设备的使用手册按设备型号排列，编目工作没有影响出入。',
    '保管员把消防通道的例行检查时间录进了后勤日历。',
    '会议通知贴在办公室门口，值班人员无需参加本次例会。',
    '票据和登记簿均留在门岗，办公室按周收集归档。',
    '盘点结束后要清点所有工具，遗失情况由发现人员单独记录。',
    '分拣区的隔板已经固定，工作人员检查了转角处的防护设施。',
    '近期值班表使用电子版本，纸质版本仍存放在接待台抽屉中。',
    '过道清洁工作在下午完成，当天负责清洁的人员已经离开。',
    '现场负责人收到维修人员的电话，计划在下周统一检查。',
    '外来文件交给办公室核对，工作人员将按签收时间登记。',
    '资料复核结束后，将带有签名的原始表单送回文件室。',
    '进入机房前先登记工牌号码，离开时在同一张登记表签字。',
    '工作人员把碎纸机和备用纸箱搬离了档案室入口，通道已经清空。',
    '等待进场的访客需要在遮雨棚停留，收到通知以后再到指定的门岗。',
    '清点人员重新检查了用来固定纸张的夹具，损坏的物品已单独装袋。',
    '通勤车按照现有时刻表运行，停车位置以现场管理员的指引为准。',
    '办公室按部门保管各自的设备台账，阅览结束以后须放回原处。',
    '工作台面上的旧标签已经移除，后续标签交给维修人员统一制作。',
    '后台系统的维护安排在闭馆之后，现场将暂时采用纸笔登记。',
    '例行巡查的补充说明单独装订，阅读完毕请按原顺序摆放。',
    '房间外墙的告示由后勤部门负责维护，搬运结束后仍须保持通畅。',
    '机房内的电缆已经检查，施工队将卷线器收回到走廊尽头。',
    '接待台为外来人员准备了临时通行证，发放记录由专人保存。',
    '消防设备的使用说明存放在门岗，演练完成后另填一份签字表。',
    '早班已经完成开门检查，设备出现异常时请随时联系值班主管。',
    '保安人员逐一核对当日安装的临时护栏，并把记录交给负责人。',
    '外部工程的附件将转送到材料室，接收人需要在交接表上签字。',
    '培训结束后讲师收回了讲义，剩余的复印纸留给下周值班人员。',
    '门厅的显示设备已切换到节能设置，现场的开关暂由接待处管理。',
    '楼层巡查由不同班组轮流承担，每个班组保留自己的值班记录。',
    '办公区过道的装卸时间已经调整，具体安排以当班通知为准。',
)


def spans(offsets, full, values):
    result = {}
    for name, literal in values.items():
        start = full.index(literal)
        end = start + len(literal)
        result[name] = [i for i, (a, b) in enumerate(offsets) if b > start and a < end and a < b]
        if not result[name]:
            raise ValueError(f'no token covers {name}')
    return result


def prompt_for(tok, code, target, assigned, notes, length, frame, early):
    labels = [f'{prefix}{code:06d}' for prefix in ('N', 'K', 'R', 'T')]
    hues = [*assigned, '白', '黑']
    if frame == 'register':
        intro = '库区交接原始登记。下列单据和巡检记录按录入顺序排列。'
        lines = [f'货箱编号：{name}；箱体颜色：{hue}。' for name, hue in zip(labels, hues, strict=True)]
        ask = f'只依据这份登记回答：编号 {labels[target]} 的箱体是什么颜色？只写颜色，不写说明。'
    else:
        intro = '出入库工单汇编。操作记录和设备备注按照整理顺序附后。'
        lines = [f'工单核验［{name}］，外壳标记为「{hue}」。' for name, hue in zip(labels, hues, strict=True)]
        ask = f'查询外壳标记：{labels[target]}。请给出对应颜色，答案只有颜色。'
    before, after = (5, 12) if early else (10, 8)
    if length == 'extended':
        before += 3
        after += 6
    n = before + after + 2
    while n <= len(notes):
        left = [intro, *notes[:before], lines[2]]
        center = [lines[0], notes[before], lines[1], lines[3]]
        right = [*notes[before + 1:n], ask]
        user = '\n'.join(left + center + right)
        full = tok.apply_chat_template([{'role':'user', 'content':user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        encoded = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        if len(encoded['input_ids']) >= MIN_TOKENS[length]:
            positions = spans(encoded['offset_mapping'], full, {'record0':lines[0], 'record1':lines[1]})
            slots = []
            for line, hue in zip(lines[:2], assigned, strict=True):
                start = full.index(line) + line.index(hue)
                slots.append(next(i for i, (a,b) in enumerate(encoded['offset_mapping']) if a <= start < b))
            return {'input':user, 'prompt':full, 'labels':labels, 'token':{'ids':encoded['input_ids'],
                    'slots':slots, 'regions':positions, 'read':len(encoded['input_ids'])-1}}
        n += 1
    raise ValueError('insufficient distinct background text')


def build(tok):
    choices = {hue:[tok.encode(form, add_special_tokens=False)[0] for form in (hue,hue+'色')]
               for hue in COLORS}
    if any(len(tok.encode(form, add_special_tokens=False)) != 1 for h in COLORS for form in (h,h+'色')):
        raise ValueError('main score requires single token answer forms')
    if len({i for ids in choices.values() for i in ids}) != 4:
        raise ValueError('ambiguous answer tokens')
    rows = []
    for split_index, (split, count) in enumerate(SPLITS.items()):
        for i in range(count):
            code = 410000 + split_index * 10000 + i
            notes = random.Random(SEED + code).sample(NOTES, len(NOTES))
            target, early = i % 2, (i // 2) % 2 == 0
            length = ('standard', 'extended')[(i // 4) % 2]
            frame = 'dispatch' if split == 'heldout_frame' else 'register'
            family = f'lc-{split}-{i:03d}'
            pair = []
            for arm in range(2):
                assigned = COLORS[::(-1 if arm else 1)]
                row = prompt_for(tok, code, target, assigned, notes, length, frame, early)
                row.update(case_id=f'{family}-{arm}', family_id=family, split=split, arm=arm,
                           frame=frame, length=length, target=target, early=early, choices=choices,
                           expected=assigned[target], assigned=assigned)
                pair.append(row)
            validate_pair(pair)
            rows.extend(pair)
    return rows


def validate_pair(pair):
    a, b = pair
    ta, tb = a['token'], b['token']
    differences = [i for i, (x,y) in enumerate(zip(ta['ids'],tb['ids'],strict=True)) if x != y]
    if differences != ta['slots'] or ta['slots'] != tb['slots'] or ta['regions'] != tb['regions']:
        raise ValueError(f"material differs outside the two color positions: {a['family_id']}")
    if Counter(ta['ids']) != Counter(tb['ids']) or a['expected'] == b['expected']:
        raise ValueError(f"color or token inventory mismatch: {a['family_id']}")
    if min(ta['read'] - pos for pos in ta['slots']) < 140:
        raise ValueError(f"source too close to query: {a['family_id']}")
