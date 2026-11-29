"""Close out the six-frame crossed flowering-species study with estimates, exceptions and receipts."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from close_flower_name_path import archive,memo
from flower_genus_frame_cross import D,BASE,read,rows,save,file_sha,checked_dir,STAGES
from flower_cross_statistics import SHAPES
NAME='同一批真实植物的六种问法-研究总结.md';TITLE='同一批真实植物跨六个问法：家族组成、选词与实物花色'

def report(w):
    s=read(w/'statistics.json');r=read(w/'conclusion.json');v=read(w/'validation.json');groups=read(w/'quartets.json');record=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl')
    stage={q['family_id']:q['stage'] for q in qs};by=defaultdict(dict)
    for g in groups:by[g['family']][g['frame']]=g
    assert len(groups)==432 and len(by)==72 and all(len(v)==6 for v in by.values())
    counts=Counter(sum(q['shape']=='genus' for q in v.values()) for v in by.values());flags=Counter(sum(q['shape']=='mixed' for q in v.values()) for v in by.values())
    def pp(x):return f"{100*x:+.1f}"
    def interval(z):return f"{pp(z['mean'])} [{pp(z['ci99'][0])}, {pp(z['ci99'][1])}]"
    lead={'wording':'措辞效应达到预设的主导门','cohort':'家族组成差异达到预设的主导门','unresolved':'两者谁占主导仍未分清'}[s['legacy_primary']]
    lines=['# '+TITLE,'',f"同一批 288 个真实植物物种现在各有六种英文问法，共 {len(record):,} 道完整自由生成记录。逐题复用 {r['old']} 个已有回答，实际新增 {r['new']:,} 个此前没出现的物种与问法组合。原先两个不同组、不同问法之间的严格随属差距，经交叉比较，{lead}。",'',
    '## 固定植物换问法，或固定问法换家族','',
    '每组有两个属和两个相同的种加词，四个学名均真实存在。同一属的两种都答同色、另一属两种也都答同色、两属答色不同，才记一个“严格随属”的四格。存在三个同答一个异答等情况归为混合。所有 72 组都收到了相同六种完整问法。外部颜色参照始终是开放花朵的典型色。','',
    '|24 个四格的来源|问法 1|问法 2|问法 3|问法 4|问法 5|问法 6|','|---|---:|---:|---:|---:|---:|---:|']
    for i,lab in enumerate(('原发现组','原确认组','原留出组')):lines.append('|'+lab+'，严格随属组数|'+'|'.join(str(round(24*z)) for z in s['matrix']['genus'][i])+'|')
    for i,lab in enumerate(('原发现组','原确认组','原留出组')):lines.append('|'+lab+'，混合组数|'+'|'.join(str(round(24*z)) for z in s['matrix']['mixed'][i])+'|')
    lines+=['',f"72 组中，六问全都严格随属的有 {counts[6]} 组，一次也没有的有 {counts[0]} 组，其余 {72-counts[0]-counts[6]} 组随措辞进出这种形状。六问全为混合的有 {flags[6]} 组。",'',
    '重点复查原确认组问法 4 与原留出组问法 6 的差异。把两个组都放在两种问法下，分别计算同一组换问法的平均变化 W、同一问法换组的平均变化 C。原来的差距精确等于 W+C。下表单位是百分点，区间是整家族分层重采样的 99% 区间。家族组成包含词形、知识熟悉度等差异；样本分组没有随机施加给物种。','',
    '|终点|原差距|措辞 W|家族组成 C|W−C|','|---|---:|---:|---:|---:|']
    for key,lab in [('genus','严格随属比例'),('mixed','混合比例'),('delta_switch','仅换属相对仅换种加词的改答率'),('truth_hits','实际花色命中')]:
        ds=s['decomposition'][key];lines.append('|'+lab+'|'+'|'.join(interval(ds[k]) for k in ('legacy','wording','cohort','wording_minus_cohort'))+'|')
    vs=s['variance']['genus'];lines+=['',f"对完整 72×6 的严格随属指示量做平衡平方和分解，家族占 {vs['family']:.1%}，固定问法占 {vs['frame']:.1%}，其余占 {vs['residual']:.1%}。每格只有一次确定性生成，余项把家族对问法的不同反应和其他个别差异放在一起。这一描述量与上面针对两个特定组、两种特定问法的差距分解使用不同分母。",'',
    '## 开封前的预测能否命中','',
    '从每组已知的两个问法拟合六种形状的概率。把所有缺格预测和输入哈希写入文件后才加载模型，预测冻结哈希为 '+r['frozen_forecasts']+'。共有 288 个未见四格，四格内四个物种共同构成一个结果。多类别 Brier 损失为所有形状的 Σ(p−y)²，越低越好。外部特征包括两属的独立花色分布差、跨属种加词分布差、分词数、词频差和冻结的颜色词根标记。对每个目标家族，外部模型拟合时剔除了该家族。','',
    '|预测方法|开封前可用的信息|Brier 损失|严格随属二元损失|混合二元损失|','|---|---|---:|---:|---:|']
    for k,n,l in [('global','全局基线','其他家族的形状频率'),('frame','问法','其他家族对该问法相对同批另一问法的反应'),('family','家族','本家族已知两问的形状'),('family_frame','家族与问法','以上两项加权组合'),('external','外部特征','植物资料与名字特征，无本家族模型答案'),('external_frame','外部特征与问法','外部特征加其他家族的问法效应')]:
        lines.append(f"|{n}|{l}|{s['loss'][k]['mean']:.4f}|{s['binary_loss'][k][0]:.4f}|{s['binary_loss'][k][2]:.4f}|")
    lines+=['','增益为基线损失减去候选损失。候选要至少降低 0.02，整家族配对 99% 区间下界也要大于零。']
    for k,n in [('family_frame_global','家族与问法对全局'),('family_frame_frame','家族与问法对只看问法'),('family_frame_family','加问法对只看本家族两问'),('external_global','外部特征对全局')]:
        a=s['contrasts'][k];lines.append(f"{n}的增益为 {a['mean']:+.4f} [{a['ci99'][0]:+.4f}, {a['ci99'][1]:+.4f}]。")
    lines+=['',f"有本家族两问的预测门{'通过' if s['known_family_gate'] else '未通过'}。全新家族可用的外部特征预测门{'通过' if s['unseen_family_gate'] else '未通过'}。本轮的材料和六种问法都曾参与研究，缺格在采集前没有运行。具体物种和全新句式上的推广须另做检验。",'',
    '## 模型有没有说对花的真实颜色','',
    '|问法|资料色命中|按同属资料众数|换属后改答率|换种加词后改答率|两者概率总变差之差|完整单色作答|','|---|---:|---:|---:|---:|---:|---:|']
    for f in range(6):
        grp=[g for g in groups if g['frame']==f];avg=lambda k:np.mean([g[k] for g in grp]);donor=np.mean([g['truth_hits']-g['truth_adv']['genus'] for g in grp])
        lines.append(f"|{f+1}|{avg('truth_hits'):.1%}|{donor:.1%}|{avg('switch_g'):.1%}|{avg('switch_e'):.1%}|{avg('delta_tv'):.3f}|{avg('formatted'):.1%}|")
    for k,label in [('one source','单数据库'),('corroborated','跨库一致')]:
        a=s['strata'][k];lines.append(f"{label}的 {a['species']} 个物种六问命中率为 "+'、'.join(f'{v:.1%}' for v in a['accuracy'])+'。')
    for k,l in [('cue','命中冻结色根'),('no_cue','未命中冻结色根')]:
        a=s['strata'][k];lines.append(f"{l}的四格共 {a['n']} 组。"+('严格随属比例依次为 '+'、'.join(f'{z:.1%}' for z in a['pure'])+'。' if a['n'] else ''))
    lines+=['','## 原题与反例','']
    seen=set()
    for label,test in [('六问均保持严格随属',lambda a:sum(g['shape']=='genus' for g in a)==6),('同一组随问法在严格随属和混合之间切换',lambda a:{'genus','mixed'}<={g['shape'] for g in a}),('只换种加词也能改变答词',lambda a:any(g['shape']=='epithet' for g in a))]:
        item=next(((fam,sorted(v.values(),key=lambda z:z['frame'])) for fam,v in by.items() if fam not in seen and test(list(v.values()))),None)
        if item:
            fam,g=item;seen.add(fam);lines+=['**'+label+'。** '+' / '.join(g[0]['names'])+'。资料依次为 '+' / '.join(g[0]['reference'])+'。','']
            for z in g:lines.append('问法 '+str(z['frame']+1)+'　'+' / '.join(z['words'])+'。')
            lines.append('')
    lines+=['## 可复核的原场与下一步','',
        f"每题可以检索完整文本、输入和输出 token、实际色词、资料来源及原运行。核对了 {v['native_values']:,} 个 B39 原生门 G、值 U 和乘积 A，包括所有 576 个父记录。八单元直接显示，打开 SHA 匹配的原分片可查其余单元。新增题有 {v['original_heads']} 份原生 B28/H6 的 128 通道输出，加上早期发现题，共 {v['source_fields']} 份属名分源 ΣpV。旧题未保存的头字段显示具体原因。这里只观察正常前向；2026 年 11 月 26 日旧第三组的 9/24 和未做干预仍按原判定。",'',
        '若只用名字与资料的预测过门，可冻结系数后到完全不同的属、不同种加词和两个全新句式中检验它。如果只在已看过同一家族的两问后能预测，优先把少量校准题与待测物种分开：用另两种同属植物校准，再预测没问过的同属物种，并保留独立属、真实异色和未校准基线。可以预测模型会说哪种颜色与能预测真实物种花色，分别过门后再检验 B28/H6、B39 八单元及残差旁路。','',
        f"本机 Qwen3-14B BF16 快照 {read(D/'plan.json')['acquisition']['model_snapshot']}。连续通道与注意力概率取生成首步的提示末位置。此处原题的物种名在前、种加词在后，无法只凭名字变化确定模型利用了分类学、词形还是相对位置。正式运行 {r['run']}。"]
    correct=sum(row['word']==row['expected'] for row in record)
    group_rate=np.mean([g['switch_g'] for g in groups])
    epithet_rate=np.mean([g['switch_e'] for g in groups])
    lines+=['','## 从这批植物回看几十万种物品的目标','',
        f'六问合计，Qwen 回答的色词有 {correct:,}/{len(record):,} 次符合资料（{correct/len(record):.1%}）。配对只换属名时，{group_rate:.1%} 的对照改变了实际答词；只换种加词时为 {epithet_rate:.1%}。六次问的是同一批物种，独立的比较单位为 72 个四格。以上是完整回答的比较；预测四格回答形状使用另一个评分终点。',
        '', '前期植物档案在 269,720 个标准化物种名中登记了 119,522 个带花色参照的名字。以 1,569 个多来源一致的留出物种检验，只按全局最常见色猜中 38.56%，参考同属其他植物可猜中 69.47%。这是对外部实物属性的预测。另一次按概率抽样的 192 种植物中，模型两问加权命中 44.0% 和 46.8%，同属参照基线为 66.8%。两套抽样分母分别保留。',
        '', '照片资料有 957,685 个带色实例，760,742 个能定位到 4,312 个词义。实际给文本模型测过的照片与人类典型色材料合计 1,421 个不同英文名称。150,372 个留出照片实例上，同类照片的颜色频率、模型只读名称、全局常见色的命中份额依次为 48.40%、34.89%、27.89%。商品资料另有 145,615 个去重款号，6,674 项符合单类型、主图、单基本色要求；只用商品类型，即使对每类都选样本里最有利的颜色，命中上限为 38.85%。这三种覆盖分别按物种、图内实例和款号统计。',
        '', '原模型干预定位了选词的一个末端。在 27 个绿色和 12 个灰色参照照片物类中，分别抑制 B39 的相应 32 单元组，相对旋转对照使颜色分差下降。绿组两问下降 2.275、2.260 logit，灰组为 1.509、1.408，两组重叠 12 个单元。山丘题的 green 变为 brown；碎石题的 gray 变为冒号。78/78 题恢复原值后重现原输出。两组继续细分到共同的 12 个和各自的 20 个后，等剂量实验未确认它们有固定分工。提供两行资料时 B28/H21 参与了选源；无资料的植物学名任务中，B28/H6 的属名来源写入和 B39 八单元的梯度归因属于观察。尚缺从特定物种身份经这个头、这组单元到正确花色的独立干预。',
        '', '两项预测门本轮均未通过。现有分类器不能据此扩展到几十万物种，原定全新家族转移与头部干预继续关闭。下一项可以独立检验资料可靠、同属实际异色的物种：提前冻结物种自身的备选颜色、同属其余物种的色频和不含答案的全新问法，以整句正确命名及逐物种超越同属基线为终点。先查询既有同属异色、部位及别名测试；如果找不到能增加独立证据的材料，登记容量与原因。只有稳定的正确辨色通过行为门和功效检查，才检验选择属名、种加词的头与 B39 写入之间是否存在可恢复的因果连接。']
    txt='\n'.join(lines)+'\n'
    (w/'research-report.md').write_text(txt+'\n[六问逐题三维](cross-3d.html)\n',encoding='utf8')
    (D/NAME).write_text(txt+f'\n[六问逐题三维](../routine-work/{w.name}/cross-3d.html) · [正式中心读回](closeout.json)\n',encoding='utf8')

def close(w):
    assert not read(w/'browser-check.json')['errors']
    return archive(w,D,{'research-report.md':'derived','cross-3d.html':'derived','cross-lookup.sqlite3':'derived','validation.json':'reproducibility','browser-check.json':'reproducibility'},['flower_cross_review.py','flower_cross_replay.html','test_flower_frame_cross.cjs','build_object_colour_index.py'])

def finish(w):
    ack=read(D/'closeout.json');done=read(D/'readback.json');r=read(w/'conclusion.json');assert ack['run']==r['run'] and not ack['missing']
    assert done['browser-check.json']==file_sha(w/'browser-check.json')
    saved={q['case_id']:q for q in rows(w/'case_results.jsonl')};clean=[];size=0
    for p in w.glob('gap-*.checkpoint.json'):
        a=read(p);assert p.resolve().parent==w and a['run']==r['run'] and a['freeze']==r['frozen_forecasts'] and all(done[f]==h for f,h in a['fields'].items()) and all(all(saved[z['case_id']][k]==z[k] for k in ('output','generated_ids','color_scores','raw','head')) for z in a['rows'])
        size+=p.stat().st_size;clean.append(p.name);p.unlink()
    for n in ('tmp','cross-browser-tmp'):
        f=w/n
        if f.is_dir() and f.resolve().parent==w and not any(f.iterdir()):f.rmdir();clean.append(n)
    save(D/'cleanup.json',dict(files=clean,bytes=size))
    txt=(w/'research-report.md').read_text(encoding='utf8').split('\n',1)[1].split('[六问逐题三维]')[0].replace('\n## ','\n### ')
    memo(3153,'实存植物身份与六种问法交叉验证',txt+f"\n冻结 flower_genus_frame_cross.py freeze，采集 run_routine_test.py -- collect，复核 flower_cross_review.py、test_flower_frame_cross.cjs 和 close_flower_frame_cross.py。仅清理本轮读取哈希一致的重复检查点和空目录，释放 {size:,} 字节。\n\n[系统总结](../../../{(D/NAME).relative_to(ROOT).as_posix()}) · [逐题回放](../../../{(w/'cross-3d.html').relative_to(ROOT).as_posix()})",ack)
if __name__=='__main__':{'report':report,'archive':close,'finish':finish}[sys.argv[1]](Path(sys.argv[2]).resolve(strict=True))
