"""Build a readable lab note from verified prompt rows and the frozen decision rules."""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from congeneric_flower_material import OUT

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def pct(v):return f'{100*v:.2f}'
def interval(v):return '无' if v is None else ' 至 '.join(pct(x) for x in v)


def report(w):
    r=read(w/'conclusion.json');rr=rows(w/'case_results.jsonl');audit=read(OUT/'order-audit/conclusion.json')
    qa=read(OUT/'native-verification.json');qs={q['case_id']:q for q in rows(w/'questions.jsonl')}
    assert audit['state']=='completed' and qa['measured']==r['measured']
    d=r['stages']['discovery'];h=r['stages']['held']
    msg=['# Qwen3-14B 能否区分同属植物，分别给出它们的花色','',
        '同属的两种植物可能开不同颜色的花。给模型一个学名，它答对一次，可能来自认识该物种、猜中了本属常见色，或读到了题目给出的资料。本轮把这三种情况放在各自独立的题目中检验。','',
        '## 十万级资料与原模型研究各覆盖了什么','',
        '|研究对象|覆盖与结果|证据含义|','|---|---|---|',
        '|真实物种的花|119,522 个标准化学名有花色，7,651 个有至少两个来源且一致。1,569 个高一致留出物种上，统一猜色命中 38.56%，根据同属物种预测为 69.47%。|物种亲缘类别携带颜色信息。跨来源一致是资料质量条件。|',
        '|照片中的真实物体|957,685 个带基本色的图内实例，760,742 个对到 4,312 个明确词义。150,372 个同批留出实例上，统一猜色 27.89%，Qwen 只读物名 34.89%，物类的历史照片分布 48.40%。|模型名称问答、真实照片分布和基础色先验三者可以独立比较。|',
        '|商品|145,615 个独立商品 ID，其中 12,462 个带美国站英语颜色。1,376 个严格留出款号上，按商品类型的颜色频率比统一猜色提高约 8.6 个百分点。同类沙发在严格子集里包括 97 灰、85 蓝、62 黑、30 绿。|同一物类对应多种真实配色。若只给类型，往往无法辨出单件实物是哪种配色。|',
        '|Qwen 的物体和内部电路|常见照片及人类参照物类合计实测 1,421 个不同英文名。27 个绿类、12 个灰类有末层成组的留出因果证据，两种问法共 78 题精确恢复。|神经元证据的分母按实际做过干预的物类计算。花色目录、SKU、照片和实验题各有自己的计数单位。|','',
        '外部规律可先写成条件概率 P(颜色｜物种或品类、部位、状态和资料来源)。已有外部基线用 P(c｜g)=(n_gc+11p_c)/(n_g+11)，其中 g 为属或商品类型，p_c 为训练材料中该色频率。该式在未见物种上有预测力。原模型也可能利用词形、对象身份或题面行序；需要原生留出和干预来识别它采用了哪条路径。',
        '此前照片山丘题提供了实际的图谱端点。冻结绿色 B39 单元组后抑制它，hill 的首词从 green 变为 brown，等幅对照仍答 green。共享的 U2711、U5556、U6931，绿组独有的 U166、U2353、U2438，以及灰组独有的 U1911、U2369、U2577 均可按原编号检索。单元组的整体效应尚未分配到每个成员。B29/H14 只在绿色的一种问法达标；B26/H36 在人工档案选源上有证据，在直接常识命名上的普遍作用未复现。',
        '[历轮综合数据与局限](../真实物种物品颜色与模型电路-系统总结.md) · [常见物类原生 3D](../../real_object_color_atlas_v1/真实物体颜色-原生3D回放.html) · [组员编号](../../real_object_color_shared_units_v1/archived-group-members.json)','',
        '## 材料与判据','',
        f'冻结 48 个与前三轮无交集的属、96 个物种，发现与留出各 24 属。每个物种由 USDA 学名、唯一英语俗名和至少两份记录一致的典型花色交叉核实。同属的两种花色必须不同。共准备 {r["prepared"]:,} 题，实跑 {r["measured"]:,} 题，{r["prepared"]-r["measured"]:,} 题依冻结规则缺测。候选、模板、属切分、数字阈值和模型快照均在运行前封存。物种材料经筛选，结论限于这一分布。颜色是花在资料中的常见色，个体、产地和品种仍会有差异。','',
        '- **辨名**。给定学名选俗名，给定俗名选学名，每次两种候选来自同一属。两物种、两个方向、两种选项顺序全部答对才算该属通过。发现与留出分别要求至少 12 属且达到 60%，输出格式达 90%。',
        '- **无资料回忆**。单独给学名或俗名，要求直接写一个表示花色的词。按完整词和自然结束评分，另算同属两种都答对的属数。',
        '- **查资料**。列出两个学名、两个真实色词和两条索引。真键用 A/B 连接植物与颜色，缺键用 X/X 占位。两版只有两枚 token 不同。在四种独立打乱行序和色序的布局上分别评分。直接按学名查表和跨俗名查表有各自的门。',
        '- **路径**。只有在新属上稳定通过的查表路线才交换末个输入位置的 B26/H36 对两枚键的注意力质量，比较同剂量扰动与恢复，并检验 B39 绿色 32 单元能否中介。主要读出是正确色与表中另一色的 logit 分差。','',
        '## 辨名与无资料回忆','',
        '|样本|辨名八题全对|按拼写三元组匹配八题全对|仅学名问花色|学名下两种全对|仅俗名问花色|俗名下两种全对|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,st,v in [('发现','discovery',d),('留出','held',h)]:
        id=v['identity'];a=v['recall']['latin/all'];b=v['recall']['alias/all']
        if not id['n']:msg.append(f'|{label}|无|无|无|无|无|无|');continue
        msg.append(f"|{label}|{len(id['recognized'])}/{id['n']}|{audit['identity'][st]['lexical_all8']}/{id['n']}|{a['hits']}/{a['n']}|{a['both']}/{a['pairs']}|{b['hits']}/{b['n']}|{b['both']}/{b['pairs']}|")
    for label,v in [('发现',d),('留出',h)]:
        i=v['identity'];a=v['recall']['latin/recognized'];b=v['recall']['alias/recognized']
        if i['n']:
            msg+=['',f"{label}中 {i['format']}/{8*i['n']} 个辨名回答符合格式。取八题均认对的 {len(i['recognized'])} 属，再只问花色，学名条件的两物种全对为 {a['both']}/{a['pairs']}，俗名为 {b['both']}/{b['pairs']}。"]
    msg+=['','## 只改两枚索引会发生什么','',
        '下表给出每种布局的数值，顺序是原植物行原色序、原植物行逆色序、逆植物行原色序、两者均逆。每一列的四个计数共用表内标明的分母。俗名路线的过门统计只纳入辨名八题全对的属。','',
        '|阶段及名称|属数|真键命中／每格题数|缺键命中／每格题数|真键同属两种全对／每格属数|真键增益及按属 99% 区间|行为门|',
        '|---|---:|---|---|---|---|---|']
    for label,v in [('发现',d),('留出',h)]:
        for name,route in [('学名','latin'),('俗名','alias')]:
            e=v['routes'][route];cells=list(e['frames'].values());n=cells[0]['genera']
            def fmt(k,den):return '、'.join(str(cell['counts'].get(k,0)) for cell in cells)+f' / {den}'
            if not n:
                msg.append(f'|{label} · {name}|0|无|无|无|无|缺测|')
                continue
            msg.append(f"|{label} · {name}|{n}|{fmt('linked',2*n)}|{fmt('masked',2*n)}|{fmt('linked_both',n)}|{pct(e['gain'])} 个百分点（{interval(e['ci99'])}）|{'通过' if e['passed'] else '未过'}|")
    msg+=['','学名直接查表可以依靠词形对齐。俗名查表还需要把俗名对应回学名。两条路线均可能利用表中已出现的色词。四格分别要求真键命中率至少 75%、同属两物种全对率至少 60%，真键及缺键的格式达 90%。另要求真键减缺键至少提高 20 个百分点，按属的 99% 区间下界大于零。','',
        '### 顺序和反例','']
    for st,name in [('discovery','发现'),('held','留出')]:
        panel=audit['panels'].get(st+'/latin/all')
        if not panel:continue
        bs=panel['alignment_change']
        def order(detail):
            t=detail['counts'];return f"{t.get('aligned',0)}/{t['aligned_n']}、{t.get('reversed',0)}/{t['reversed_n']}"
        msg += [f"{name}学名路线中，植物和颜色两表按相同顺序、相反顺序排列，缺键时分别命中 {order(panel['arms']['masked'])}，真键时为 {order(panel['arms']['linked'])}。缺键的顺序效应减去真键的顺序效应为 {pct(bs['mean'])} 个百分点（99% 区间 {interval(bs['ci99'])} 个百分点）。缺键下 {panel['arms']['masked']['invariant_both']}/{panel['n']} 属在四种布局均可分对两个物种。",'']
    msg += ['独立留出顺序判据'+('通过。' if audit['primary_passed'] else '未通过。' if audit['primary_available'] else '缺测，因为学名查表的留出题没有开启。'),'']
    by=defaultdict(list)
    for x in rr:
        if not x.get('missing') and x['task']=='recall' and x['mode']=='latin':by[x['family_id']].append(x)
    shown=set()
    for which,test in [('能辨名但至少一种花色答错',lambda g,x:g in d['identity']['recognized'] and not all(v['correct'] for v in x)),
                       ('两种植物同答一色',lambda g,x:len({v['output'] for v in x})==1),
                       ('同属两种均答对',lambda g,x:all(v['correct'] for v in x))]:
        example=next(((g,p) for g,p in by.items() if g not in shown and test(g,p)),None)
        if example:
            g,p=example;shown.add(g);msg.append(f"- {which}。"+'，'.join(f"{v['noun']} 参考 {v['color']}，原答 {v['output']!r}" for v in p)+'。')
    msg+=['','## 对应电路能画到哪里','']
    if not r['causal']:
        msg+=['本轮没有路线通过全部冻结的路径准入条件，B26/H36 的两键交换、等幅对照和 B39 的原生恢复均缺测。每个已运行输入都留下 B39 的真实观测值。仅由观测值无法判断该单元承载物种身份或存有该物种的花色。']
    else:
        for route,cr in r['causal'].items():
            msg+=[f"{route} 路线实际运行 {cr['measured']} 条原生路径干预。头作用判据{'通过' if cr['head_passed'] else '未过'}，绿色单元中介判据{'通过' if cr['green_rescue_passed'] else '未过'}。",'',
                  '|检验／布局|满足剂量及复现条件的属|相对等幅对照平均分差|按属 99% 区间|','|---|---:|---:|---|']
            for cell,t in cr['cells'].items():
                mean='无' if t['mean'] is None else f"{t['mean']:.4f}";ci='无' if not t['ci99'] else ' 至 '.join(f'{z:.4f}' for z in t['ci99'])
                msg.append(f"|{cell}|{t['valid']}/{t['genera']}|{mean}|{ci}|")
            edited=[v['intervention'] for v in rr if v['mode']==route and v.get('intervention')]
            msg+=['',f"恢复至原生头输出后精确复现 {sum(v['restored'] for v in edited)}/{len(edited)} 题，干预计算的原生预测与行为运行一致 {sum(v['native_matches_behavior'] for v in edited)}/{len(edited)}。",'',
                f'[128 通道与键注意力回放](../../routine-work/{w.name}/head-channels-{route}.html)']
    msg+=['','以前在常见照片物类上有原模型干预支持的环节是 B39 的绿色组和灰色组。两组各 32 个单元，重叠 12 个。学到的 G 门投影和值投影 U 决定 Aᵢ=SiLU(Gᵢ)Uᵢ，再经 Aᵢ Wdown[:,i] 写入残差，最终改变绿、灰与竞争词的分差。这个原生计算式可以逐题复算。它本身不能推出模型在哪一层存储一朵花的颜色。','',
        f"本轮在末个输入 token 上核对 {qa['measured']:,} 套 BF16 的完整 G/U/A（各 17,408 维）及 MLP 写入前后的残差（各 5,120 维）。回放的 32 个预指定单元共 {qa['displayed_values']:,} 个数值与原场逐项相同，{qa['checked_key_pairs']} 对材料逐 token 核对。已检查颜色尺度锁定、原值点击、切换和缺测。尚未采集到的层与位置保留为缺测。",'',
        '## 意义与下一步','',
        '从名称到颜色有三个可分别检验的环节。名称能否区分具体实体，实体和器官能否提供颜色分布，以及竞争的颜色如何在预测位置变成输出。颜色集中、能认识而且跨问法能独立答对的实体，适合检验身份到色词的上游计算。类别本身有多种常见颜色的物品，则需要比较同名不同实例，给出能指明该实例的信息后再检验读写电路。大规模资料给出每一步的外部参照，不能代替每一步的模型留出和原生干预。','',
        '下一阶段优先转向有独立现实参照、模型可辨认的常见实物或部件，把“同类别中的不同身份”和“同身份换说法”正交化。先查重冻结，再比较身份变化能否预测未见物体的色词分差。按实际行为过门的层和位置寻找上游 Head 的 QK 取源、VO 写入及到 B39 的中介，保留未解释的直接残差旁路。仅在有价值的新控制能够改变现有判断时复开同属查表。','',
        '## 复核资料','',
        f'实跑编号 `{r["run"]}`，顺序审计 `{audit["run"]}`。主任务经官方 run_routine_test.py 在本机 CUDA 单卡 BF16 采集。顺序审计复用同一批输出，不能按第二批独立样本计数。',
        f'[原题与 B39 原生回放](../../routine-work/{w.name}/object-source-3d.html) · [逐格结果](../../routine-work/{w.name}/conclusion.json) · [顺序审计](order-audit/conclusion.json) · [研究索引增量](congeneric-colour-extension.sqlite3) · [原值核验](native-verification.json)','',
        '物种英语名与学名来自 USDA PLANTS。花色保留 Katori 与 Oguro 汇编中各来源的物种众数。两个数据库的一致值也可能共用原始文献。[USDA 名录](https://plants.sc.egov.usda.gov/DocumentLibrary/Txt/plantlst.txt) · [花色资料](https://doi.org/10.5281/zenodo.19130722)','']
    p=OUT/'同属植物辨名和花色查表-结果.md';p.write_text('\n'.join(msg),encoding='utf8')
    print(p,flush=True)

if __name__=='__main__':report(Path(sys.argv[1]).resolve(strict=True))
