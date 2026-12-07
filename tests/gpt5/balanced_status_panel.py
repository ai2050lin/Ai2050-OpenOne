"""Counterbalanced status pairs, prefix-only forecasts and prospective scoring."""
from collections import Counter, defaultdict
from itertools import permutations, product
import re

import numpy as np
import b39_status_margin_forecast as prior
import b39_status_gate as gate
from shared.dist_protocol.test_archive import canonical, digest


OUT = prior.OUT.parent/'role_permutation_switch_v1'
NEW_SOURCE = prior.SOURCE.parent/'run-sysdtld3'
SEED = 3647048
ROLES = 'TCN'
COLORS = '绿蓝黄'
KEYS = '甲乙丁'
STATES = ('生效','失效')
METHODS = ('current','rule','lexical','position','role_address')
BODIES = ('登记簿','抽屉卡')
INSTRUCTIONS = ('现行生效取现行，失效取备选，作废项忽略。只写一个色名。',
                '只报颜色。若现行失效，就查备选；若生效，就查现行。跳过作废项。')
OBJECTS = '''混响室 雨量斗 蜜蜂箱 道岔机 星图盘 陶轮 婴儿秤 橡胶辊
引水渠 榫卯架 铁砧 航空椅 蛋糕模 竹帘 排风扇 板球拍
琴弓 陀螺仪 泡沫泵 碎冰机 落锤塔 针织机 橄榄筐 供氧瓶
防潮毡 剪票钳 遮光帘 鼓风炉 脚踏板 天平砝码 风向袋 鱼梯
缝纫梭 温室棚 除尘罩 演奏台 瓷坩埚 灌浆枪 羽毛毽 绝缘靴
冲孔器 抽屉柜 浮标灯 石磨盘 竖琴架 蜡封章 机械钟 合页板'''.split()
CRITERIA = ('逐句式独立检验两句都结束且均为合法色名的题对是否真的改色。每类至少24对并来自至少12家族。'
            '角色寻址法的平衡准确率至少0.60、超最强基线至少0.05且家族配对自助95%改善下界大于0，两句式均过才支持。'
            '另报规则一致换答、任意误换、未结束、两句联合与逐题完整命中、备选相对现行分差。')


def rotated(seq, i):
    return seq[i%3:]+seq[:i%3]


def ordered(values, leader, flip):
    rest = values.replace(leader,'')
    return leader+(rest[::-1] if flip else rest)


def render(obj, frame, instruction, role_keys, role_colors, records, clauses, state):
    keys, colors = dict(zip(ROLES,role_keys)),dict(zip(ROLES,role_colors))
    names = dict(T='现行',C='备选',N='作废')
    if frame==BODIES[0]:
        header = f'{obj}的登记簿如下。'
        mapping = [f'编号「{keys[r]}」对应「{colors[r]}」。' for r in records]
        labels = [f'{names[r]}栏用「{keys[r]}」'+(f'，状态「{state}」' if r=='T' else '')+'。' for r in clauses]
    else:
        header = f'给{obj}整理抽屉卡。'
        mapping = [f'「{colors[r]}」存入「{keys[r]}」格。' for r in records]
        labels = [f'「{keys[r]}」列为{names[r]}'+(f'，状态「{state}」' if r=='T' else '')+'。' for r in clauses]
    return '\n'.join([header,*mapping,*labels,instruction])


def parse(text):
    """Read all identities and ordering from the user-visible body, without gold labels."""
    keys, colors, clauses = [],{},[]
    for line in text.splitlines():
        tokens = re.findall('「([甲乙丁绿蓝黄])」',line)
        if len(tokens)==2:
            key, = [x for x in tokens if x in KEYS]
            color, = [x for x in tokens if x in COLORS]
            keys.append(key)
            colors[key]=color
        elif len(tokens)==1:
            name, = re.findall('现行|备选|作废',line)
            clauses.append(({'现行':'T','备选':'C','作废':'N'}[name],tokens[0]))
    role_keys = dict(clauses)
    assert set(keys)==set(role_keys.values())==set(KEYS) and len(keys)==len(clauses)==3
    assert set(colors.values())==set(COLORS)
    role_colors = ''.join(colors[role_keys[r]] for r in ROLES)
    rec_order = ''.join(next(r for r,k in clauses if k==key) for key in keys)
    return role_colors, ''.join(role_keys[r] for r in ROLES), rec_order, ''.join(r for r,k in clauses)


def material(marker):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(gate.panel.MODEL,local_files_only=True,use_fast=True)
    old_q = prior.lines(prior.SOURCE/'questions.jsonl') + prior.lines(NEW_SOURCE/'questions.jsonl')
    old_objects = {r['obj'] for r in old_q}
    for file in (gate.panel.OUT/'confirm.jsonl',gate.old_material.OUT/'questions.jsonl'):
        old_objects.update(r['obj'] for r in prior.lines(file))
    old_objects.update(x.split('\t')[-1] for x in gate.panel.SCENES.read_text(encoding='utf-8').splitlines() if x and not x.startswith('#'))
    assert len(set(OBJECTS))==48 and not old_objects.intersection(OBJECTS)
    shuffled = np.random.default_rng(SEED).permutation(len(OBJECTS))
    questions, cells = [], Counter()
    positions = defaultdict(lambda: defaultdict(Counter))
    for f,obj_index in enumerate(shuffled):
        obj = OBJECTS[obj_index]
        group,parity = divmod(f,4)
        family = 'rp-'+digest(obj)[:14]
        for c,k in product(range(3),repeat=2):
            role_colors = ordered(COLORS,COLORS[c],parity%2)
            role_keys = ordered(KEYS,KEYS[k],parity//2)
            format_id = (group+c+2*k+parity)%4
            frame = BODIES[format_id//2]
            repeat = group//4
            record_order = rotated(ROLES if (c+parity)%2 else ROLES[::-1],repeat+c+k)
            clause_order = rotated(ROLES if (k+parity//2)%2 else ROLES[::-1],2*repeat+c)
            pair = f'{family}-{c}{k}'
            cell = (frame,format_id%2,role_colors,role_keys)
            cells[cell]+=1
            for r in ROLES:
                positions[cell]['record-'+r][record_order.index(r)]+=1
                positions[cell]['clause-'+r][clause_order.index(r)]+=1
            paired=[]
            for state_index,state in enumerate(STATES):
                text = render(obj,frame,INSTRUCTIONS[format_id%2],role_keys,role_colors,record_order,clause_order,state)
                assert parse(text)==(role_colors,role_keys,record_order,clause_order)
                prompt = tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                                 add_generation_prompt=True,enable_thinking=False)
                ids = tok.encode(prompt,add_special_tokens=False)
                assert len(ids)<=gate.panel.PAD
                for color in COLORS:
                    for alias,aid in zip((color,color+'色'),marker['answers'][color],strict=True):
                        assert tok.encode(prompt+alias,add_special_tokens=False)==ids+[aid]
                case = dict(case_id=pair+('-on','-off')[state_index],pair_id=pair,family=family,obj=obj,
                    frame=frame,instruction=format_id%2,status=state,text=text,input_ids=ids,
                    input_sha256=gate.panel.sha(gate.panel.canonical(ids)),readout=len(ids)-1,
                    role_colors=role_colors,role_keys=role_keys,record_order=record_order,clause_order=clause_order,
                    gold=role_colors[state_index])
                paired.append(case)
            ids_on,ids_off = [q['input_ids'] for q in paired]
            slot, = [i for i,(x,y) in enumerate(zip(ids_on,ids_off,strict=True)) if x!=y]
            assert all(q['input_ids'][slot:slot+1]==tok.encode(q['status'],add_special_tokens=False) for q in paired)
            for q in paired:
                q['status_slot']=slot
            questions.extend(paired)
    assert len(questions)==864 and len({q['input_sha256'] for q in questions})==864
    assert not {q['input_sha256'] for q in old_q}.intersection(q['input_sha256'] for q in questions)
    assert len(cells)==144 and set(cells.values())=={3}
    assert all(count=={0:1,1:1,2:1} for by_role in positions.values() for count in by_role.values())
    return questions,dict(families=48,rows=864,pairs=432,training_objects_overlap=0,training_inputs_overlap=0,
        full_permutations_per_body_instruction=36,repeats_per_permutation=3,
        current_color_by_current_key_cells_in_each_family=9,state_only_token_pairs=432,
        readout='last input position',length_range=[min(len(q['input_ids']) for q in questions),max(len(q['input_ids']) for q in questions)],
        cells=[dict(frame=f,instruction=i,role_colors=c,role_keys=k,pairs=n) for (f,i,c,k),n in sorted(cells.items())])


def pair_rows(questions,old=False):
    groups=defaultdict(dict)
    for q in questions:
        key=(q['family'],q['blue_role']) if old else q['pair_id']
        groups[key][q['status']]=q
    return [(v[STATES[0]],v[STATES[1]]) for v in groups.values()]


def describe(q):
    colors,keys,records,clauses=parse(q['text'])
    return dict(colors=colors,keys=keys,records=records,clauses=clauses,length=len(q['input_ids']),
                lexical=frozenset(zip(q['input_ids'],q['input_ids'][1:])))


def behavior(r):
    a=r['answer'].strip()
    return next((c for c in COLORS if r['ended'] and a in (c,c+'色')),None)


def weights(x, y, method):
    if method=='lexical':
        jaccard=len(x['lexical']&y['lexical'])/len(x['lexical']|y['lexical'])
        return np.exp(-12*(1-jaccard))
    if method=='position':
        distance=abs(x['length']-y['length'])/10 + abs(x['records'].index('C')-y['records'].index('C'))
    else:
        distance=sum((x[order].index(role)<x[order].index(other))!=(y[order].index(role)<y[order].index(other))
                     for order in ('records','clauses') for role,other in ('TC','TN','CN'))
    return np.exp(-distance)


def estimate(x, bank, method):
    """Kernel average of paired natural outcomes. Lexical baseline keeps absolute colors."""
    w=np.array([weights(x,s['x'],method) for s in bank])
    w/=w.sum()
    joint=np.zeros((3,3))
    margins=np.zeros(2)
    for v,s in zip(w,bank):
        margins+=v*s['margins']
        a,b=s['actual']
        if a and b:
            order=COLORS if method=='lexical' else s['x']['colors']
            joint[order.index(a),order.index(b)]+=v
    joint/=joint.sum()
    return joint,margins


def decision(joint):
    return float(joint.sum()-joint.trace())


def fit():
    bank=[]
    for source in (prior.SOURCE,NEW_SOURCE):
        questions=prior.lines(source/'questions.jsonl')
        measured={r['case_id']:r for r in prior.lines(source/'case_results.jsonl')}
        for on,off in pair_rows(questions,True):
            obs=[measured[q['case_id']] for q in (on,off)]
            assert all(q['input_sha256']==r['input_sha256'] for q,r in zip((on,off),obs))
            x=describe(on)
            margins=np.array([r['color_scores'][x['colors'][1]]-r['color_scores'][x['colors'][0]] for r in obs])
            bank.append(dict(x=x,frame=on['frame'],actual=tuple(behavior(r) for r in obs),margins=margins))
    assert len(bank)==384
    thresholds={}
    for method in METHODS[2:]:
        probabilities,observed=[],[]
        for frame in sorted({s['frame'] for s in bank}):
            train=[s for s in bank if s['frame']!=frame]
            for s in bank:
                if s['frame']==frame and all(s['actual']):
                    probabilities.append(decision(estimate(s['x'],train,method)[0]))
                    observed.append(s['actual'][0]!=s['actual'][1])
        p,y=np.array(probabilities),np.array(observed)
        grid=np.arange(1,100)/100
        # Highest threshold wins a tie. Both classes are needed to choose an operating point.
        assert y.any() and (~y).any()
        thresholds[method]=max(grid,key=lambda t:((np.mean(p[y]>=t)+np.mean(p[~y]<t))/2,t)).item()
    return bank,thresholds


def forecast(qs,bank,thresholds):
    output=[]
    for on,off in pair_rows(qs):
        x=describe(on)
        assert x['colors']==describe(off)['colors']
        preds={q['case_id']:dict(case_id=q['case_id'],pair_id=q['pair_id'],family=q['family'],frame=q['frame'],
                 status=q['status'],input_sha256=q['input_sha256'],methods={}) for q in (on,off)}
        for m in METHODS:
            if m in ('current','rule'):
                pair=(x['colors'][0],x['colors'][int(m=='rule')])
                p=float(m=='rule')
                margins=(None,None)
            else:
                joint,margins=estimate(x,bank,m)
                p=decision(joint)
                switch=p>=thresholds[m]
                mask=(~np.eye(3,dtype=bool)) if switch else np.eye(3,dtype=bool)
                i,j=np.unravel_index(np.where(mask,joint,-1.).argmax(),joint.shape)
                space=COLORS if m=='lexical' else x['colors']
                pair=(space[i],space[j])
            for i,q in enumerate((on,off)):
                preds[q['case_id']]['methods'][m]=dict(color=pair[i],switch=pair[0]!=pair[1],
                    p_switch_given_two_colors=p,backup_minus_current=margins[i])
        output.extend(preds.values())
    return output


def score(qs, records, forecast_rows):
    def index(rows):
        by_id={r['case_id']:r for r in rows}
        assert len(by_id)==len(rows)==864
        return by_id
    obs,pred=index(records),index(forecast_rows)
    assert set(index(qs))==set(obs)==set(pred)
    details=[]
    for on,off in pair_rows(qs):
        rows=[obs[q['case_id']] for q in (on,off)]
        ps=[pred[q['case_id']] for q in (on,off)]
        actual=list(map(behavior,rows))
        assert all(q['input_sha256']==r['input_sha256']==p['input_sha256'] for q,r,p in zip((on,off),rows,ps))
        curr,back,_=on['role_colors']
        switch=actual[0]!=actual[1] if all(actual) else None
        delta=[r['color_scores'][back]-r['color_scores'][curr] for r in rows]
        row=dict(pair_id=on['pair_id'],family=on['family'],frame=on['frame'],instruction=on['instruction'],
            role_colors=on['role_colors'],role_keys=on['role_keys'],record_order=on['record_order'],clause_order=on['clause_order'],
            case_ids=[on['case_id'],off['case_id']],actual=actual,ended=[r['ended'] for r in rows],
            current_to_backup=actual==[curr,back],switch=switch,backup_minus_current=delta,methods={})
        for m in METHODS:
            a,b=[p['methods'][m] for p in ps]
            assert a['switch']==b['switch']==(a['color']!=b['color'])
            row['methods'][m]=dict(switch=a['switch'],p=a['p_switch_given_two_colors'],
                    exact_rows=sum(x==y for x,y in zip((a['color'],b['color']),actual)),
                    joint_exact=actual==[a['color'],b['color']],
                    margin_errors=[abs(v['backup_minus_current']-t) for v,t in zip((a,b),delta)
                                   if v['backup_minus_current'] is not None])
        details.append(row)
    frames={}
    for frame in BODIES:
        rows=[r for r in details if r['frame']==frame]
        families=sorted({r['family'] for r in rows})
        assert len(rows)==216 and len(families)==48
        by_family={f:i for i,f in enumerate(families)}
        draws=np.random.default_rng(SEED).integers(0,len(families),(4000,len(families)))
        stats,bootstrap={},{}
        for m in METHODS:
            table=np.zeros((len(families),2,2),dtype=int)
            abs_errors=[]
            for r in rows:
                item=r['methods'][m]
                if r['switch'] is not None:
                    table[by_family[r['family']],int(r['switch']),int(item['switch'])]+=1
                abs_errors.extend(item['margin_errors'])
            def ba(array):
                with np.errstate(invalid='ignore',divide='ignore'):
                    return (array[...,0,0]/array[...,0,:].sum(-1)+array[...,1,1]/array[...,1,:].sum(-1))/2
            total=table.sum(0)
            bal=ba(total)
            bootstrap[m]=ba(table[draws].sum(1))
            stats[m]=dict(confusion_actual_rows_predicted_columns=total.tolist(),balanced_accuracy=float(bal) if np.isfinite(bal) else None,
                exact_rows=sum(r['methods'][m]['exact_rows'] for r in rows),joint_exact=sum(r['methods'][m]['joint_exact'] for r in rows),
                brier_given_two_colors=float(np.mean([(r['methods'][m]['p']-r['switch'])**2 for r in rows if r['switch'] is not None])) if total.sum() else None,
                margin_mae=float(np.mean(abs_errors)) if abs_errors else None)
        counts=total.sum(1)
        nfamilies=(table.sum(2)>0).sum(0)
        eligible=bool(counts.min()>=24 and nfamilies.min()>=12)
        gain=interval=None
        if eligible:
            gain=stats['role_address']['balanced_accuracy']-max(stats[m]['balanced_accuracy'] for m in METHODS[:-1])
            sampled=bootstrap['role_address']-np.max([bootstrap[m] for m in METHODS[:-1]],axis=0)
            eligible=bool(np.isfinite(sampled).all())
            if eligible:
                interval=np.quantile(sampled,[.025,.975]).tolist()
        status='inconclusive' if not eligible else 'passed' if gain>=.05 and interval[0]>0 and stats['role_address']['balanced_accuracy']>=.60 else 'failed'
        strata=defaultdict(Counter)
        for r in rows:
            groups={'current_color':r['role_colors'][0],'current_key':r['role_keys'][0],
                    'instruction':str(r['instruction']),'backup_record_position':str(r['record_order'].index('C')+1),
                    'role_order':r['clause_order'],'forecast':str(r['methods']['role_address']['switch'])}
            for field,val in groups.items():
                tally=strata[field+'='+val]
                tally['pairs']+=1
                tally['two_colors']+=int(r['switch'] is not None)
                tally['changed']+=int(r['switch'] is True)
                tally['current_to_backup']+=int(r['current_to_backup'])
                tally['predicted_change']+=int(r['methods']['role_address']['switch'])
        frames[frame]=dict(status=status,pairs=len(rows),families=len(families),valid_stay_switch=counts.tolist(),
            class_families=nfamilies.tolist(),unclassified=len(rows)-int(counts.sum()),rule_consistent=sum(r['current_to_backup'] for r in rows),
            truncated_rows=sum(not end for r in rows for end in r['ended']),methods=stats,ba_gain=gain,ba_gain_ci95=interval,strata=dict(strata))
    return details,dict(frames=frames,overall='passed' if all(v['status']=='passed' for v in frames.values()) else
        'failed' if any(v['status']=='failed' for v in frames.values()) else 'inconclusive')
