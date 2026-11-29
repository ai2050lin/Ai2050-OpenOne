"""Write the phase report from the two executions, including both successes and failures."""
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from produce_state_index import read,rows
from produce_state_sources import OUT

def report(w,ew):
    neural=read(w/'conclusion.json');phys=read(ew/'conclusion.json');v=read(OUT/'verification.json');p=read(OUT/'panel-selection.json')
    qrs=rows(w/'case_results.jsonl');g=neural['gates'];source=read(OUT/'source-summary.json')['crops']
    u=read(OUT/'ucr-reference.json')['items'];trans=Counter(tuple(a['colors'] or []) for a in u)
    measured=[r for r in qrs if not r.get('missing')];miss=len(qrs)-len(measured)
    sec=['# 同一个品种的果皮在成熟前后怎样变色，Qwen 又怎样作答','',
         '同样听到“成熟”，一只 Bartlett 梨通常由绿变黄，一只 Bosc 梨通常仍是棕色。能否在两种问法中都说对这两个品种，是检验模型是否使用品种信息的一个具体问题。','',
         '## 从十万种物品资料到一个模型选词电路','',
         '研究对象的计数分四层。物种或品项有颜色记录、模型实际回答了问题、改变某个内部部件能改变回答、从物品身份一路追到输出，各层的覆盖范围不同。下面汇总此前正式归档和本轮新增的证据。','',
         '|范围|已经验证的关系|仍待解释|','|---|---|---|',
         '|花色|269,720 个标准化物种名中，119,522 个有花色值。按属预测比统一猜色更准。在跨库一致的 1,569 个留出物种上，命中从 38.56% 提至 69.47%。|107,180 个有色物种仅一来源，另有 4,691 个存在来源分歧。即使把同属一白一绿的物种配成对，Qwen 在 31 个发现属上两种问法均为 0 属双中。|',
         '|照片中常见物品|957,685 个带基本色的图内实例。对同批 150,372 个留出实例，统一猜色、Qwen 读物名、该物类照片内的颜色频率分别命中 27.89%、34.89%、48.40%。|照片实例可重复物类，参照允许多色并分票。模型看到的是名称。|',
         '|商品|145,615 个去重商品 ID 中 12,462 个有美区英语颜色字段。严格子集的 1,376 个留出品项上，类型历史色使 24.93% 提至 33.50%。|同一类型可以有多款配色，仅凭类型无法还原每个商品的颜色。|',
         '|Qwen3-14B 英文绿灰选词|39 个常见照片物类上，每个目标色的一组 32 个 B39 单元，交集 12 个。成组抑制胜过等幅控制，78/78 道原题恢复了原结果。|尚缺跨物类、跨颜色成立的“身份 → 头 → 单元 → 选词”路径。对照片问法，B29/H14 的效果只在绿色第二问法过门；B26/H36 的既有证据来自人工档案选源。|','',
         '已能检查的物理计算位于模型输出端。例如干预绿组可让同一 hill 原题的首词由 green 变为 brown，等幅对照仍答 green。B39 的两个颜色组共享单元包括 5556、2711、6931，绿组独有示例为 166、2353、2438，灰组独有示例为 1911、2369、2577。“独有”限于这两个冻结名单。资料、分词问法和组员原始证据详见 Phase 3142。植物参照来自 [Katori 与 Oguro 原始资料](https://doi.org/10.5281/zenodo.19130722)，商品参照来自 [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)。','',
         '## 现实观察','',
         '瓦赫宁根大学 CGN 的两张性状表以种质编号和试验编号配对。只要这两个编号有一个不同，就不把两条观察当成同一次试验里的前后状态。编号对应同一材料、同一试验，资料没有标记同一颗果实。严格一致子集还排除了不同试验记录冲突和难以对应基本色的记录。','',
         '|作物|有任一期记录的材料数|同材料同试验有两期原值|严格一致、可映射基本色的材料数|',
         '|---|---:|---:|---:|']
    for crop,cn in [('pepper','辣椒'),('tomato','番茄'),('eggplant','茄子')]:
        z=source[crop];sec.append(f"|{cn}|{z['accessions']}|{z['paired_cells']}|{z['statuses']['consistent']}|")
    sec+=['',f"加州大学河滨分校另有 {len(u)} 个牛油果品种条目，{len(u)-trans[()]} 个可以直接映射两个阶段的单一基本色。其中绿到绿 {trans['green','green']} 个、黑到黑 {trans['black','black']} 个、绿到黑 {trans['green','black']} 个、紫到紫 {trans['purple','purple']} 个。保留其余条目的来源原文值和缺测。日光是模型问法的控制条件，源表没有提供逐果照度。茄子的植物学成熟期也可能已过通常食用期，问卷与食用熟度分开。",'',
         '## 利用严格更早年份的记录，能否预测下次的果色','',
         '时间记为 t。物类基线选择在 t 之前、同作物的其他材料中最常见的成熟色。第二个预测器再固定未熟色。第三个预测器在该材料以前也被观测过时，优先用它既往的成熟色。所有模型只使用已过去的年份。三者在同一组有答案的后续试验上计分。这里的预测器是从真实资料算出的统计基线。','',
         '|可用历史|试验观察行|只看作物|作物＋未熟色|再加入该材料的往年记录|',
         '|---|---:|---:|---:|---:|']
    for mode,cn in [('repeat','同一材料有往年记录'),('new','此前未见该材料')]:
        y=phys['summary']['all/'+mode];sec.append(f"|{cn}|{y['n']}|{y['hits']['crop_only']}|{y['hits']['early_crop']}|{y['hits']['accession']}|")
    z=phys['summary']['all/repeat'];n=z['n'];a=z['hits'];pp=lambda v:f'{100*v:.2f}'
    sec+=['',f"在 {z['clusters']['id']['n']} 个重复材料、{z['clusters']['experiment']['n']} 个后续试验中，同一材料的历史把准确率从 {pp(a['early_crop']/n)}% 提到 {pp(a['accession']/n)}%，增加 {pp(z['delta'])} 个百分点。按材料重采样的 99% 区间为 {' 至 '.join(pp(x) for x in z['clusters']['id']['ci99'])} 个百分点，按试验重采样为 {' 至 '.join(pp(x) for x in z['clusters']['experiment']['ci99'])}。合并判据{'通过' if z['passed'] else '未过'}。三种作物的单独分析分别受效果量或独立试验数限制。回顾性验证使用已公开资料；训练仅使用严格更早年份，不能等同于尚未发表的实地复验。",'',
         f"共有 {phys['eligible']} 个可解码的配对试验观察，其中 {phys['predicted']} 个有足够早年的比较材料。资料不完整或难以映射单色的条目另存。重复品种的历史仍有 {n-a['accession']} 次错误，保留逐条的原始编码、试验号和竞争预测。",'',
         '## 模型能利用哪些信息','',
         f"本地 Qwen3-14B BF16 冻结 {neural['prepared']:,} 个独立会话，实际运行 {len(measured):,}，依行为门保留 {miss:,} 道未开题。每个品种实际所处的作物种类写在颜色题中。另用独立原题只给品种名、请模型说出作物种类，检查它能从这个名字得到多少信息。辨出作物种类仍不保证能分清同一作物的两个品种。每道颜色题均保存完整生成和停止情况。自然结束 {sum(r['eos'] for r in measured)}/{len(measured)}。",'',
         '每个品种用两种措辞各问成熟前和成熟后。下表按问法 1、问法 2 的顺序列出“两端都答对”的品种数。作物众数为资料中该作物最常见的成熟前后组合；异例包括其他转变，个别材料前后同色。牛油果按是否改变基本色分格。','',
         '|面板|作物／条件|品种数|只给品种名、答对作物|问法 1 两端全对|问法 2 两端全对|只给作物和阶段的基线，两问法双中数|',
         '|---|---|---:|---:|---:|---:|---|']
    for stage,cn in [('calibration','常见校准'),('discovery','发现'),('held','留出'),('family-transfer','新科')]:
        panels=[v for k,v in g.items() if k.startswith(stage+'/') and v['entities']]
        if not panels:
            sec.append(f'|{cn}|缺测| | | | | |');continue
        for v0 in panels:
            labels=sorted({k.split('/',1)[1] for k in v0['cells']})
            for label in labels:
                x,y=(v0['cells'][str(i)+'/'+label] for i in range(2))
                sec.append(f"|{cn}|{label}|{x['n']}|{x['identified']}|{x['both']}|{y['both']}|{x['both_crop_stage']}、{y['both_crop_stage']}|")
    sec+=['','过门要求每格至少五个品种、完整单色格式达 90%、每个阶段至少 75% 命中、同品种双中至少 60%、至少一半能从品种名答出作物种类。品种信息在异例或牛油果面板上的增量，还需比最强基线高 10 个百分点以上，按品种的 99% 区间下界大于零。基线包含只给名称、只给阶段、给作物和阶段，以及在未入选的品种资料中按作物或名称相似性做预测。','']
    for key,st in g.items():
        if not key.startswith('discovery/'):continue
        sec.append(f"- {key} 行为门{'通过' if st['passed'] else '未过'}。"+'；'.join(f"问法 {int(f)+1} 的两阶段平均准确率相对最强基线差 {pp(s['delta'])} 个百分点（99% 区间 {' 至 '.join(pp(x) for x in s['ci99'])}）" for f,s in st['effects'].items())+'。')
    sec+=['','### 能答对和不能答对的原题','',
        '|品种|参照（前／后）|第一问法完整回答|第二问法完整回答|单给品种名能否答对作物|','|---|---|---|---|---|']
    for k in ('CALPEAR:Bartlett','CALPEAR:Bosc','UCR:hass','UCR:fuerte','BANANA:Cavendish'):
        ex=g['calibration/all']['entities_detail'][k];f0,f1=ex['frames']['0'],ex['frames']['1'];s=lambda v:' / '.join(str(x) if x is not None else '未完整作答' for x in v)
        sec.append(f"|{k.split(':')[1]}|{s(f0['expected'])}|{s(f0['output'])}|{s(f1['output'])}|{'能' if ex['identified'] else '未命中'}|")
    opened=any(k.startswith('held/') and s['entities'] for k,s in g.items())
    sec+=['','## 电路证据和边界','',
        '此前，原模型中的 B39 绿色和灰色组在 39 个常见照片物类上已有成组的抑制和恢复证据。本轮重新使用该组的原生单元编号，保存每个实际输入末位置的 G、U、A 和残差。对单元 i，有 Aᵢ=SiLU(Gᵢ)Uᵢ，其对残差的写入项为 Aᵢ Wdown[:,i]。比较某个品种两个阶段的数值可定位候选变化。要说“状态词通过某个头使该单元改答”，还要在足以区分品种的独立行为上逐边干预。','',
        '本轮'+('有品种留出被开启，按面板结果分别判断。' if opened else '两个发现面板均未过门，独立品种家族及另外一科的两种芒果保持未开封。')+'本报告没有新增经干预的状态词 → 注意力头 → B39 因果边。连续问法、统计基线、公开资料和新模型实验分别登记。名称的跨语言颜色联想、遗传亲缘、训练时模型是否见过某品种及生长条件均未完全控制。','',
        f"双阶段回放包含 {v['replay_pairs']} 组冻结原题对。已运行果色题可在 3D 选择整层 {v['full_width']:,} 个单元、既有绿组 32 个单元或手动输入编号。界面逐阶段展示参照和实际回答，可锁定色标。逐项核对 {v['full_matched_visible_scalars']:,} 个整层读数及通用回放 {v['group_matched_scalars']:,} 个预选组读数。另用 SQL 独立核对 {v['predicted_external_sql']:,} 条历史预测的可用训练计数、时间边界和首选色。",'',
        '## 下一步','',
        '下一步利用已有的跨年试验。每题只给过去年份的真实观测，让模型预测某一指定品系下一次试验的成熟色。将正确材料的历史与同作物、同早期色的另一材料历史并列，平衡行序、名称提示、颜色频率与顺序。另设完全不给历史和仅给同类历史的对照。用较晚年份的真实观测评分，保留同一材料历史也猜错的 50 次。先按品系和试验独立留出，确认模型能因选对历史而多答对，再追身份位置的注意力取源及写入、B39 的门控与残差旁路。这个任务可以检验模型读取真实记录的电路。要测模型原有的品种知识，仍须在不给记录时独立过门。','',
        f"Qwen 运行 `{neural['run']}`。外部时序运行 `{phys['run']}`。技术验收与独立科学审查分别登记。逐物查询可用 `build_object_colour_index.py lookup Bartlett`，也可按 CGN 品种编号检索原始单元格、实验年份、预测反例和实测题。",'',
        f'[成熟前后全层 3D](../routine-work/{w.name}/paired-state-3d.html) · [所有原题及缺测](../routine-work/{w.name}/all-prompts-reviewed.html) · [研究索引](produce-state.sqlite3) · [逐题统计](../routine-work/{w.name}/conclusion.json) · [跨年预测](../routine-work/{ew.name}/conclusion.json)','',
        'CGN 数据按方法表解释，保留来源工作簿、方法码、行列及实验号。牛油果采用 UCR 的品种条目。梨和香蕉校准题采用列明品种和阶段的原始资料。[辣椒](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr38.htm) · [番茄](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr37.htm) · [茄子](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr39.htm) · [UCR 牛油果](https://avocado.ucr.edu/variety-list) · [California Pears](https://www.calpear.com/our-fruit/ripening/) · [Cavendish 成熟过程研究](https://www.scielo.br/j/rbeaa/a/hdYJZyNm68TRR4V9YDrG3LH/?format=pdf&lang=en)','']
    (OUT/'果实成熟状态与颜色-研究结果.md').write_text('\n'.join(sec),encoding='utf8')

if __name__=='__main__':report(*(Path(p).resolve(strict=True) for p in sys.argv[1:3]))
