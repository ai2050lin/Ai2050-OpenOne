from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_competition_material import OUT
from fruit_history_match import rows
from fruit_history_sources import read

def render(w):
    d=read(w/'conclusion.json');qa=read(w/'component-validation.json');ui=read(w/'browser-check.json')
    p=read(OUT/'seed-reference/panel.json');cases=rows(w/'case_results.jsonl');qs={q['case_id']:q for q in rows(w/'questions.jsonl')}
    text=['# 从几十万条实物资料到 Qwen3-14B 的颜色电路','',
    '对真实物品，类别、部位、阶段和品系历史给出层层细化的颜色概率。模型能从两行记录中按编号取色，也能在无提示时用一组末层单元推动常见物体的绿、灰词。两种行为已经有各自的原模型证据。对于只给出一个罕见物种名，模型怎样从权重中取出这个物种的颜色，仍缺一条经过独立检验的完整电路。','',
    '颜色有两个不同的测量对象。对于反射表面，现实中的显色取决于照明光谱、表面反射和观察条件。这里保存的是指定物体、部位与时点的色名观测。文本模型收到编号、名称或文字记录后，实验测量它如何选择英语色词；题目中没有实物的光谱或照片像素。[国际照明委员会《色度学》](https://www.cie.co.at/publications/colorimetry-4th-edition)','',
    '## 外部参照、模型行为与因果样本','',
    '|对象与条件|覆盖与发现|','|---|---|',
    '|物种花色|269,720 个标准化名称，119,522 个有花色，7,651 个获至少两来源一致支持，4,691 个来源分歧。在 1,569 个跨库一致的留出物种上，加入同属统计使命中由 38.56% 升到 69.47%。这是现实资料上的统计预测。|',
    '|照片和商品|957,685 个带基本色的照片实例中，760,742 个能对到 4,312 个词义。相同的 150,372 个留出实例上，Qwen 只看名称的首选色命中 34.89%，按同类照片历史猜为 48.40%。145,615 个去重商品 ID 中，12,462 个有美国站颜色。颜色可以随具体款号改变。|',
    '|无提示的物种识别|同属各取一绿花、一白花的 31 对发现材料，在两问法中两种都答对的属分别是 0 和 0。Vicia cracca 参考紫，Vicia faba 参考白，无资料时两者都可答 purple。|',
    '|常见实物的末层选词|39 个常见照片物类上，绿、灰两组 B39 原生单元各 32 个，共享 12 个。两问法抑制绿组相对匹配对照多降低 2.275、2.260 logit，抑制灰组多降低 1.509、1.408。78/78 个原题可以精确恢复。共同单元包括 U5556、U2711、U6931。|',
    '|此前的人工颜色档案|B26/H36 在红、蓝、绿、黄的指定记录上参与选源。B36 八单元在两批红蓝留出中共同改变分差，128 题都保持首词。B39 红蓝候选四单元为 8578、720、6346、16269。编号 8578 也进入了真实品系的查表候选，单凭编号重叠还无法确认复用了同一功能。|',
    '|真实品系的历史|仅用严格更早的资料，923 条有本品系历史的成熟果色观测中，预测由作物及未熟色的 777/923 改善为 873/923。上一轮选入的 144 个品系有 20 个后年成熟色与往年不同。模型可能忠实读表而预测错误。|','',
    '外部原始来源见[花色数据](https://doi.org/10.5281/zenodo.19130722)、[照片标注](https://visualgenome.org/)、[商品目录](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)、[生菜种质](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr06.htm)及[亚麻种质](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr03.htm)。',
    '','## 本轮新增的检验','',
    '同一张两行颜色表，先问甲，再问乙。模型最后一个输入 token 的 B28/H21 有两个自然查询。固定甲的全部键和值，仅把该头查询换成乙的查询。按 token 所在位置，把写入变化分成甲行、乙行以及其他前缀三份。每一行包括编号、分隔符、颜色和行末换行。单删原正确颜色词也作为已有对照保留。','',
    '对位置 j，两查询给出概率 p₀ⱼ、p₁ⱼ，读到相同的值向量 Vⱼ。区域 S 的头变化为 Δhₛ = Σⱼ∈ₛ (p₁ⱼ − p₀ⱼ)Vⱼ，进入残差的写入为 WₒΔhₛ。三个区域的向量之和还原整个换查询的向量。后续层可以非线性地改变这些向量对选词的效果。选词分差是本行颜色各合法首 token 的 logsumexp，减去竞争行颜色的相应值；首词另用全词表取最大值。','',
    '192 道旧果色题复用原来的完整生成，用于核对原生数值和冻结交互项。旧果色来源按原约束额外配出 7 对，未达到独立 24 对门槛。为检验迁移，改用两个作物的成熟种子表面；题面不出现品种俗名。4,300 条可解码且有年份的观测中，按早年色不同、同作物、同后年试验及编号与已知别名不重复，选出 24 对，覆盖 19 个试验，23 对生菜、1 对亚麻。另有 180 个原表记录未能按本设计映射。两个问法覆盖真表、错配、行序、目标编号、无历史及作物历史。所选 48 份后年颜色恰好全部等于其早年参照，选对历史与预测真实颜色在这个面板重合。种子结论主要适用于生菜。','',
    '## 原模型检验结果','']
    inventory=qa['material']
    text+=['源表复核覆盖 '+str(inventory['ids'])+' 个不同种质编号。在全部可与同一编号最近早年的唯一颜色对照的 '+str(inventory['dated_repeat_unambiguous'])+' 条后年观测中，有 '+str(inventory['observed_changes'])+' 条改变颜色。每条改变均可在 component-validation.json 中按原编号与年份追溯。','']
    text+=['选入的 48 个种子品系中，黑色、白色各 23 个，棕色、绿色各 1 个。果色原题的红、橙、黄、棕与种子问法的黑、白对照，支持检验同一读表头在新颜色上的迁移。不同色对的样本量还不足以逐色宣布同等强度。','']
    if 'behavior' in d:
        text+=['|新种子问法|八次都按所问编号作答的品系对|真表预测后年|错配预测后年|不给记录|只给作物记录|比最强基线的增益|','|---|---:|---:|---:|---:|---:|---:|']
        for f,z in d['behavior']['frames'].items():
            h=z['later_hits'];text.append(f"|{int(f)+1}|{z['all8']}/24|{h['linked']}/96|{h['swapped']}/96|{h['none']}/48|{h['crop']}/48|{100*z['gain']:+.2f} 个百分点|")
        text+=['','完整回答要求自由生成小写色词并自然结束。每问法的分母包含两次行序，独立品系数为 48。逐题保留无资料时的误答、长度截断和格式差异。','']
    text+=['下表是本行颜色对另一行颜色的平均分差下降（logit）。等写入剂量列中，每题把五种方向缩到共同可达的长度，再按实际 BF16 残差位移核对。最后的优势是竞争行相对自身旋转的效应，减去正确行相对自身旋转的效应。','',
       '|材料／问法|自然减正确行|自然加竞争行|自然其他前缀|自然完整交换|等幅减正确行|等幅加竞争行|扣旋转后的竞争优势|完整交换改变首词|合格对|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for panel,label in [('old','果色旧题'),('fresh','种子新题')]:
        for f,z in d.get(panel,{}).items():
            a=z['arms'];c=z['contrasts']['same_rival_dominance'];value=c['mean']
            text.append('|'+label+str(int(f)+1)+'|'+''.join(f"{a[key]['drop']:.3f}|" for key in ('own','rival','rest','full','same_own','same_rival'))+(f'{value:.3f}' if value is not None else '无')+f"|{a['full']['flips']}/96|{z['dose']['eligible']}/24|")
    text+=['']
    for f,z in d.get('fresh',{}).items():
        c=z['contrasts']['same_rival_dominance'];text.append(f"种子问法 {int(f)+1} 的等幅优势按品系对和后年试验聚类的 99% 区间分别为 {ci(c['pair_ci99'])}、{ci(c['trial_ci99'])}。该问法对竞争行优势的冻结判据{'通过' if z['dominance'] else '未过'}。")
    if 'fresh' in d:
        a,b=(d['fresh'][str(n)]['arms'] for n in range(2))
        text+=['',f"最容易看错的是正确行的作用。把种子题的正确行单独改成换查询时的写入，本行色的优势反而增加 {-a['own']['drop']:.3f}、{-b['own']['drop']:.3f} logit。引入竞争行的写入却使优势降低 {a['rival']['drop']:.3f}、{b['rival']['drop']:.3f}。即使来源概率可精确分解，输出方向仍取决于所读的值和随后的计算。新 192 道原题单换此头查询的全词表首词改变 {a['full']['flips']+b['full']['flips']} 次。换整张表和只换这一个头是两项不同的干预。"]
    co=d['correction']
    text+=['',f"旧果色两问法的联合非加性绝对值中位数为 "+'、'.join(f"{x['interaction_median']:.3f}" for x in d['old'].values())+f"。按旧题冻结的校正开关为 {co['enabled']}，有符号校正为 {co['pooled_mean']:.3f} logit。预测只用同题两个自然单臂的分差与原生分差。"]
    for f,z in d.get('fresh',{}).items():
        ci_stat=z['contrasts'].get('fixed_interaction_gain')
        if ci_stat:text.append(f"新问法 {int(f)+1} 的绝对预测误差平均改善 {ci_stat['mean']:.3f} logit，按试验的 99% 区间 {ci(ci_stat['trial_ci99'])}。校正迁移判据{'通过' if ci_stat['passed'] else '未过'}。")
    if 'B39' in d:
        text+=['','在自然换查询后依次恢复 B39 八单元门 G、值 U、两者乘积 A，以及末层注意力后的残差和其余 MLP 单元。八单元原生编号为 6914、5605、4242、9707、3569、8578、17371、16400。每个单元写入 SiLU(Gᵢ) × Uᵢ × Wdown[:,i]。下表记录分差回升及相对等幅旋转的差值。','',
        '|新问法|恢复位置|恢复后的平均回升|超过等幅对照|有效品系对|按试验的 99% 区间|过门|','|---|---|---:|---:|---:|---|---|']
        for f,z in d['B39'].items():
            for k,label in [('G','八个门'),('U','八个值'),('GU','八个乘积'),('bypass','注意力后残差'),('remaining','其余 MLP 单元'),('all_mlp','整个末层 MLP')]:
                info=z[k];matched=info.get('matched');avg=matched.get('mean') if matched else None
                text.append(f"|{int(f)+1}|{label}|{info['absolute']['mean']:.3f}|"+(f'{avg:.3f}' if avg is not None else '无')+'|'+(str(matched['eligible'])+'/24' if matched else '无')+'|'+(ci(matched['trial_ci99']) if matched else '无')+'|'+('通过' if info.get('passed') else '未过' if matched else '只测回升')+'|')
        text+=['','残差恢复涵盖进入末层 MLP 前已写入当前位置的全部信息。这里能区分它与当层 MLP 的贡献，无法仅据它定位更早哪一层提供信号。恢复臂可能交互，各值不宜换算为相加的百分比。']
    for reason in ('missing_fresh','missing_B39'):
        if reason in d:text+=['','跳过后续步骤的冻结原因：'+d[reason]]
    text+=['','## 具体反例与复核','']
    for stage in ('reserve','seed'):
        cx=[r for r in cases if r['stage']==stage and 'components' in r]
        for flip in (True,False):
            r=next((r for r in cx if (r['components']['tops']['full']!=r['components']['tops']['native'])==flip),None)
            if not r:continue
            q=qs[r['case_id']];a=r['components'];text.append(f"- {q['id']}，{q['trial']}，问法 {q['frame']+1}，行序 {q['order']+1}。记录色 {q['own']}、竞争色 {q['other']}，后年实测 {q['actual']}。原回答 {r['output'].strip()}；换查询使分差由 {a['margins']['native']:.3f} 变到 {a['margins']['full']:.3f}，全词表首 token 从 {a['tops']['native']} 变到 {a['tops']['full']}。")
    wrong=[r for r in cases if r.get('stage')=='seed' and r.get('output') is not None and r.get('arm')=='swapped' and r['output'].strip()!=r['actual']]
    if wrong:
        r=wrong[0];text.append(f"- {r['id']} 的错配表给 {r['supplied']}，完整输出 {r['output'].strip()}，后年真实观测为 {r['actual']}。可见查表能力与参照本身的准确性需要单独检验。")
    text+=['',f"冻结 {len(qs)} 题，记录 {d['measured']} 道真实完整生成或已校验的旧生成。{qa['measured']} 道有来源干预，逐题检查原生恢复、概率、128 通道向量、输出投影、掩码和反例。NumPy 与 CUDA 全部实测题逐位置来源概率最大绝对差 {qa['max_errors']['softmax']:.3g}，区域投影最大绝对差 {qa['max_errors']['VO']:.3g}。新面板的 {qa['seed_native_crosschecks']} 道来源干预与首次生成所采 B39 原始激活及残差逐位一致。Chrome 实际核对第 127 通道、色标、缺测视图和点击 token。",'',
    '## 科学边界与下一阶段','',
    '目前可分解的过程是，给出具体观察记录后，模型如何在两个品系之间检索并写出色词。只有物名时，模型可能借助物类常见色、名称线索或某个特定品系的记忆。现有实物总量充足但大部分身份尚无行为和原模型干预，英语基本色也压缩了花纹、混色及深浅。照片标注和跨数据库的分歧应作为结果保留。多种测量都来自同一台机器和一个模型快照，正式研究结论仍需独立复算。','',
    '判断模型能否从权重中取出物种自身的颜色，优先查重后寻找已经能在无色词、同属不同色对照上稳定答对的物品族，冻结整属和问法后再做原模型因果检验。另以相同真实身份、相同表结构的非颜色属性作选择性对照，区分编号选源与颜色词写入。统一的机制需要预测新物品、未见颜色组合和错答条件。','',
    '本轮运行 '+d['run']+'。同题浏览见[逐 token 三维回放](query-components-3d.html)，原生数据与缺测可由[逐题档案](case_results.jsonl)及[可检索索引](query-components.sqlite3)回查。']
    report='\n'.join(text)+'\n'
    (w/'research-report.md').write_text(report,encoding='utf8')
    # Preserve relative links in the stable report directory.
    prefix='../routine-work/'+w.name+'/'
    for target in ['query-components-3d.html','case_results.jsonl','query-components.sqlite3']:report=report.replace(']('+target+')',']('+prefix+target+')')
    (OUT/'物品颜色与来源电路-系统总结.md').write_text(report,encoding='utf8')

def ci(v):return '无' if v is None else f'[{v[0]:.3f}, {v[1]:.3f}]'

if __name__=='__main__':render(Path(sys.argv[1]).resolve(strict=True))
