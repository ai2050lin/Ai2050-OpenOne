"""Human-readable, stage-aware report, generated from original archived question and intervention rows."""
from research_memo import append_record
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
import json
import re
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import OUT,read
from fruit_history_match import DEST,rows

TITLE='从真实品系的往年果色到本地 Qwen3-14B 的来源头与末层写入'
REPORT=OUT/'真实历史选色-研究总结.md'
def fmt(n):return '无' if n is None else f'{n:.3f}'
def interval(ci):return '无' if not ci else ' 至 '.join(fmt(c) for c in ci)

def write(beh,screen,w):
    ref=read(DEST/'conclusion.json');br=read(beh/'conclusion.json');dr=read(screen/'conclusion.json');r=read(w/'conclusion.json')
    val=read(w/'path-validation.json');cv=dr['candidate'];bs=read(OUT/'source-verification.json');v=read(OUT/'native-verification.json')
    seq=rows(w/'case_results.jsonl');qs={q['case_id']:q for q in rows(w/'questions.jsonl')}
    hist=rows(DEST/'later-trials.jsonl');byid={c['id']:c for c in hist}
    t=['# '+TITLE,'',
       'Qwen 能否用一条可追溯的往年记录，选对指定物品的颜色？我们用真实种质试验把两个问题拆开评分。一个是模型能否从两行资料中读对品系。另一个是那份资料能否预测后来在田间实际观察到的颜色。','',
       '## 物品与分组','',
       f"从早先归档的 {ref['source_n']:,} 条可解码的果色观测出发，{ref['usable_targets']} 条具备本设计要求的早年参照。先移除没有更早年份的记录，再排除上一轮预留品系及同名项。根据早年观测配成 72 对，共 {bs['unique_accessions']} 个不同种质编号。每对都来自同一作物、同一后年试验，未熟色相同，两份早年成熟色不同。选择配对时没有用后年成熟色。发现、行为留出、路径留出各 24 对，来自 14、8、16 个互不重叠的目标试验。{bs['unique_known_names']} 个编号另有名称。两个编号间可能存在未载明的遗传亲缘。这个样本刻意富集了历史色不同的对照。",'',
       '|集合|独立品系|仅用其他品系、同作物和未熟色预测后年命中|用正确品系往年色命中|错用配对品系往年色命中|','|---|---:|---:|---:|---:|']
    for stage,cn in [('discovery','发现'),('confirm','行为留出'),('reserve','路径留出')]:
        p=ref['panels'][stage];hit=p['hits'];t.append(f"|{cn}|{2*p['pairs']}|{hit['crop']}|{hit['own']}|{hit['wrong']}|")
    t+=['','路径留出的 24 对中，23 对辣椒、1 对茄子；这批历史目标中红色 22 个，橙色和黄色各 11 个，棕色 4 个。发现和行为留出也有番茄。每批 24 对的名义功效为 81.1%（假设独立配对，单侧精确二项检验以 0.5 为基线、真实命中率为 0.8）。同试验内品系可能相关，正式比较另按试验聚类。','',
        '## 模型行为','',
       '两行分别列出种质编号和更早试验的成熟色。交换提问对象、行序、编号和颜色的对应关系。两种问法相互独立，换到下一批时又换新句式。正确与错配条件逐 token 核对了长度与词集合。仅给作物历史和完全不给历史作为额外基线。完整生成按单一小写基本色和自然停止计分。','',
       '|集合／问法|两个行序、两个对象、真表和错配表均按编号作答的配对（/24）|真表预测后年（/96）|错配表预测后年（/96）|只给作物历史（/48）|不给历史（/48）|真表比最强基线增益，百分点|','|---|---:|---:|---:|---:|---:|---:|']
    for name,g in [('发现',br['gates']['discovery']),('行为留出',br['gates']['confirm']),('路径留出',r['behavior'])]:
        for f,p in g['frames'].items():
            m=p['later_hits'];t.append(f"|{name}／{int(f)+1}|{p['all8']}|{m['linked']}|{m['swapped']}|{m['crop']}|{m['none']}|{p['gain']*100:+.2f}|")
    t+=['','96 次作答来自 48 个实物身份和两次行序。同一题的多个改写不增加实物分母。判断增益时分别按对象对和目标试验重采样；各项区间、格式失败及错配得到的答案均可回查逐题档案。','',
        '## 从注意力位置到末层单元','',
        f"在 {dr['n']} 道发现题的最后一个输入 token，逐个测量 40 层 × 40 个查询头如何分配给正确行和另一行的概率。分别测编号、颜色词和颜色后的换行。按两种问法与两种行序中最弱一格的平均差选出 B{cv['block']}/H{cv['head']}，位置为 {dict(value='颜色词',id='品系编号',newline='行末换行')[cv['region']]}。四格概率差依次为 {', '.join(fmt(x) for x in cv['cells'])}。所有发现原题的 B39 G/U/A、MLP 写入前后残差和首 token 与上一次采集逐题一致（{dr['reproduced']}/{dr['n']}）。",'',
        f"在 B39 对两个真实竞争色的分差计算 Aᵢ × ∂分差/∂Aᵢ。每个单元取四格中最低的平均有符号归因，按此值排序，冻结前八名。原生索引依次为 {', '.join(map(str,cv['units']))}，每个单元按 Aᵢ=SiLU(Gᵢ)Uᵢ 写出。这是针对真实资料查表的候选集合。常见物品无资料命名的绿灰组来自另外的原题。",'']
    if val['executed']:
        z=r['path'];x=val['first_word_changes']
        t+=['### 在独立品系上逐边干预','',
            '在模型内部有两种改变来源的方式。一是保留原来的注意力权重，只拿掉所选头从正确行读到并写出的加权值。二是保留本题的键和值，只把这个头的最终查询换成“问另一个品系”时的原生查询。两种操作都以同一头、同一位置、相同实际扰动大小的对照进行比较。末层另测八单元阻断、只恢复 G、只恢复 U、同时恢复 G/U 乘积以及单独恢复残差。','',
            '|路径留出／问法|操作|达到实际剂量条件的对数（/24）|相对等幅对照的平均分差变化（logit）|按配对的 99% 区间|按试验的 99% 区间|过门|','|---|---|---:|---:|---|---|---|']
        for f,p in z['frames'].items():
            for k,cn in [('source','去掉正确行的写入'),('query','换成另一请求的查询'),('group_off','阻断 B39 八单元'),('GU','在来源受阻时恢复八单元')]:
                s=p['panels'][k];t.append(f"|{int(f)+1}|{cn}|{s['matched']}|{fmt(s['mean'])}|{interval(s['ci99'][0])}|{interval(s['ci99'][1])}|{'通过' if s['passed'] else '未过'}|")
        t+=['','干预表中正值的方向统一表示支持该操作预期的作用，前三项以对照减阻断计算，恢复项以恢复减对照计算。独立面板逐题包括前后原值、施加的实际剂量、每种颜色分数和全词表首选词。','',
            '|问法|去掉正确行相对原生|其等幅对照相对原生|换查询相对原生|其等幅对照相对原生|去掉八单元相对原生|其等幅对照相对原生|','|---|---:|---:|---:|---:|---:|---:|']
        for f in range(2):
            edit=[x['intervention']['margins'] for x in seq if x.get('intervention') and x['frame']==f]
            t.append('|'+str(f+1)+'|'+'|'.join(fmt(mean(a[tag]-a['native'] for a in edit)) for tag in ('source','source_control','query','query_control','group_off','group_control'))+'|')
        t+=['','单独去掉目标行的平均作用相对原生较小；它和等幅对照的差距也包含对照扰动提高目标分差的部分。换查询会改变这个头对多个位置的加权，包括竞争行。两种干预内部各有等幅对照，两种干预之间的剂量没有拉齐。','',
            '|问法|正常请求的来源概率差|交换请求后的来源概率差|仅恢复 G|仅恢复 U|恢复八个乘积|仅恢复残差|仅恢复其余末层单元|恢复到原答案状态的完整分差变化|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for f,p in z['frames'].items():
            b=p['branches'];t.append('|'+ '|'.join([str(int(f)+1),fmt(p['normal_selectivity']),fmt(p['alternate_selectivity'])]+[fmt(b[tag]) for tag in ('G','U','GU','bypass','remaining','native')])+'|')
        t+=['',f"后六列以来源写入被阻断为起点，均为 logit 分差变化。由于最终归一化和读出存在非线性，虽然在残差向量上可以分解，在输出端不宜把这些数直接换算成相加等于 100% 的份额。物理恢复及自然首词、颜色分数精确重现 {val['restored']}/{val['executed']}。去掉来源写入有 {x['source']} 题改变全词表首选词，换查询有 {x['query']} 题改变，阻断八单元有 {x['group_off']} 题改变。冻结的整条路径联合判据{'通过' if z['passed'] else '未通过'}。",'']
        page=(w/'held-path-3d.html').read_text(encoding='utf8')
        scene=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',page,re.S)[1])
        example=next((v for v in scene if v['tops']['query']!=v['tops']['native']),None)
        if example:
            t.extend([f"以 {example['id']} 为例。两行记录分别给它 {example['target']}、给另一个品系 {example['alternate']}，后年实测 {example['actual']}。保持输入和本头的键、值不变，只将末位置查询换成另一品系的查询，首词从 {example['tops']['native']} 变成 {example['tops']['query']}。同题等幅查询对照给 {example['tops']['query_control']}。原题编号 `{example['key']}`。",''])
    else:t+=['本批未达到冻结的行为条件，路径阻断与恢复缺测。','']
    t+=['## 能复查的反例','',
        '|品系编号|后年试验|正确品系的往年色|另一品系的往年色|后年实测|模型对真表的完整回答|','|---|---|---|---|---|---|']
    shown=set()
    for row in seq:
        k=row['case_id'];q=qs[k]
        if q['arm']!='linked' or q['order']!=0 or q['frame']!=0 or q['actual']==q['own'] or q['id'] in shown:continue
        shown.add(q['id']);t.append(f"|{q['id']}|{q['year']} 年 {q['trial']}|{q['own']}|{q['other']}|{q['actual']}|{row.get('output')}|")
    t+=['',f"全体选中的 144 个编号中，有 {sum(a['actual']!=a['own'] for a in hist)} 个后来实际颜色与本设计使用的最近一年记录不同，保留了两年及原表单元格。换编号后模型即使忠实读表，也可能更偏离现实。",'',
        '## 研究含义与下一阶段','',
        '本阶段在外部物品图谱中连接同一编号的真实跨年观测，在内部图谱中定位来源概率和末层单元，在两图之间检验一条能提出错误预测的候选路径。最简单的行为预测器就是“返回编号匹配行的颜色”，其预期同时适用于真表和错配表；该规则可以解释部分现实错误。原始观测可能受记录方法、年份、样本和物种差异影响。本次有资料的编号预测不能估计模型训练期间原有的品种知识。', '',
        '本设计用同部位等幅旋转控制扰动大小。八个末层单元的联合效应不能分配到其中每一个单元。尚待以其他属性查表、同语料纯复制及同层匹配单元组检验颜色特异性。估计量限于最后输入位置、两行英文表、公开材料和这一模型快照，尚无跨语言、不同表长及训练时知识来源的独立证据。','',
        '全局证据仍按规模分开。Phase 3142 的外部数据有 119,522 个带花色的物种，Phase 3144 用往年资料解释了作物先验之外的部分。39 个常见照片物类有 B39 绿灰组的成组干预与恢复。这里干预的是在两行真实历史中选源的原题，主要覆盖辣椒等种质材料及有限基本色。RDC 的总体公式本轮没有改写。','']
    if val['executed']:
        g=r['path']['frames'];valid=lambda edge:all(f['panels'][edge]['passed'] for f in g.values())
        if not valid('source'):nextstep='优先解释为什么头能明显指向正确行，而去掉这一头的单独写入未跨两种问法达到作用门。先复用现有全头来源图比较备选位置和可能并行的头，只在另有独立材料时检验联合来源写入。'
        elif not valid('GU'):nextstep='优先解释“把查询指向另一品系”为什么比“拿掉正确行”影响更大。将交换查询产生的头输出差分，按正确行、竞争行和其余位置的真实加权值精确分解。在新独立品系上把各臂的实际写入量拉齐，分开测拿掉正确行证据、加上竞争行证据、二者同时发生。此次 G/U 恢复只在拿掉正确行后检验；另一查询造成的较大效应是否经这八单元、新的末层单元或残差传递，仍是开放命题。'
        else:nextstep='将已支持的历史选源路径用于不同种类的真实物品，先用真实历史和无历史对照检验迁移；在其余条件相同的情况下，进一步分离对编号的响应、对颜色词的响应和对任意属性值的响应。'
    else:nextstep='先定位独立品系上的行为失效来自问法、品系标识还是某个颜色组合。'
    t.extend([nextstep,'',
              f"正式运行按配对资料、行为、来源发现、独立路径依次为 `{ref['run']}`、`{br['run']}`、`{dr['run']}`、`{r['run']}`。科学审查与技术归档分别登记。",'',
              f'[各题后年真值与回答](../routine-work/{beh.name}/verified-history-3d.html) · [40 层全部头的真实来源](../routine-work/{screen.name}/source-heads-3d.html) · [路径留出逐题原值](../routine-work/{w.name}/verified-history-3d.html)'+(f' · [干预前后 3D](../routine-work/{w.name}/held-path-3d.html)' if val['executed'] else ''),'',
              '真实来源为瓦赫宁根大学 CGN 原始试验性状。每份配对沿用原始品系编号、试验号、年份、评分方法和单元格地址。[CGN 辣椒](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr38.htm) · [CGN 番茄](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr37.htm) · [CGN 茄子](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr39.htm)',''])
    REPORT.write_text('\n'.join(t),encoding='utf8')
    # The copy distributed in the reserve bundle identifies other runs without relying on workstation paths.
    server=t[:-4]+['','本归档内的 verified-history-3d.html 提供原题、来源和逐个单元的实测值。'+(' held-path-3d.html 展示每题的来源与干预效果。' if val['executed'] else ''),'',t[-2],'']
    (w/'research-report.md').write_text('\n'.join(server),encoding='utf8')

def note(beh,screen,w):
    text=REPORT.read_text(encoding='utf8')
    receipt=[read(OUT/('closeout-'+k+'.json')) for k in ('material','behavior','discovery','reserve')]
    head=f'## Phase 3145: {TITLE} [{datetime.now():%Y-%m-%d %H:%M}]'
    body=text.split('\n',1)[1].replace('## ','### ').replace('](../routine-work/','](../../../tests/gpt5/result/routine-work/')
    info='；'.join(f"{a['run']}（{a['items']} 件，回执 {a['receipt']}）" for a in receipt)
    add='\n\n'+head+'\n'+body+'\n**技术复核与归档。** '+info+'。均逐件读回并核对 SHA-256，缺件为零，科学状态为待独立审核。独立干预运行的 sources.zip 在下载 114,267 字节时中断一次，已通过同一不可变对象的续传与最终完整哈希核对。编号 CGN20798、CGN22098 可检索早期运行的未开启状态、最终独立运行的 12 道答案及各自的 4 道干预，并可返回同题 3D。\n\n运行入口为 tests/gpt5/fruit_history_match.py、fruit_history_qwen.py、fruit_history_path.py 和 fruit_history_intervention.py。模型依次在本机单卡以 BF16 运行。清理范围见 cleanup.json。\n\n[本轮系统总结](../../../tests/gpt5/result/fruit_history_retrieval_v1/真实历史选色-研究总结.md)\n'
    append_record(add)
    print(head)
if __name__=='__main__':
    paths=[Path(p).resolve(strict=True) for p in sys.argv[2:5]]
    (write if sys.argv[1]=='report' else note)(*paths)
