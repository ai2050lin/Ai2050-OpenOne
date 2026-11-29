"""Finalize the GPT5 research memo using verified technical receipts and frozen outcomes."""
from research_memo import append_record
from datetime import datetime
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from produce_state_index import read
from produce_state_sources import OUT

def add(w,ew):
    r=read(w/'conclusion.json');cpu=read(ew/'conclusion.json');verified=read(OUT/'closeout.json');qa=read(OUT/'verification.json')
    assert all(not x['missing'] for x in verified.values()) and qa['measured']==r['measured']
    prior=read(ROOT/'tests/gpt5/result/flower_species_colour_v1/congeneric-alias-card/order-audit/runtime-recovery.json')
    gates=r['gates'];modes=[]
    for name,v in gates.items():
        if name.startswith('discovery/'):
            label='牛油果' if name.endswith('avocado') else 'CGN 三种作物'
            effects='、'.join(f"{z['delta']*100:+.2f}" for k,z in sorted(v['effects'].items()))
            modes.append(f"{label}（{v['entities']} 个品种）{'通过' if v['passed'] else '未过'}，两问法分别 {effects} 个百分点")
    modes='；'.join(modes)
    counts=[]
    for key in ('genebank','avocado'):
        g=gates['discovery/'+key]
        for cell in sorted(k[2:] for k in g['cells'] if k.startswith('0/')):
            a,b=[g['cells'][str(i)+'/'+cell] for i in range(2)]
            counts.append(f"{cell} {a['both']}、{b['both']}/{a['n']}")
    tags=cpu['summary']['all/repeat'];new=cpu['summary']['all/new'];neural=verified['qwen'];ph=verified['historical']
    title='同一实物品种的成熟状态、往年预测与 Qwen 选词'
    number=3144;date=datetime.now().strftime('%Y-%m-%d %H:%M')
    header=f'## Phase {number}: {title} [{date}]'
    text=f"""

{header}

**新增问题。** 前一轮发现两张名单的表面顺序可使无键查花色大幅变动。本轮原题不提供色词，固定具体品种和未切开的果皮，仅改变所问物理阶段。以 CGN 辣椒、番茄、茄子的种质编号与试验编号对齐未熟和植物学成熟性状，并补充 UCR 牛油果果皮熟前熟后、California Pears 及 Cavendish 原始研究。两本 CGN 原表的列序并非总相同，必须按试验号和各自评分方法解码。2,948 个 CGN 材料中严格一致的有 1,844 个，分别为辣椒 947、番茄 612、茄子 285。原始同次试验双期有 4,023 对。另有 UCR 牛油果 115 个条目，110 个双期可映射。来源记录为品系与试验，不等同于对每一颗果实的跟踪。照明和遗传亲缘也未完全控制。

**物理参照的独立时序检验。** 预测某材料 t 年的成熟色，只用早于 t 年的资料。比较其他材料的作物众数、再给同一未熟色的条件众数，以及加入本材料过去成熟色的众数。严格在同年结束后才把该年的全部真值加入历史。3,037 个两端可解码的种质试验行中可预测 {cpu['predicted']:,} 行。有本材料过去记录的 923 行，三者分别正确 766、777、873；最后两者相差 +10.40 个百分点。99% 区间按 697 个材料重采样为 +7.08 至 +13.98，按 75 个试验重采样为 +6.70 至 +14.61。合并主门通过；分作物的作用量或独立试验数仍受限。此前未见该材料时，作物先验正确 {new['hits']['crop_only']}/{new['n']}，再给早期颜色为 {new['hits']['early_crop']}/{new['n']}。这项结果刻画现实记录中可被取用的信息，不计作模型的正确率。

**本地 Qwen3-14B。** 已作中英文正式查重并核对四个父运行。预先冻结实际模型和 tokenizer、品种名称家族、原题、颜色原值、替代预测和行为/路径门。每对在两个独立会话里问同一部位的不同阶段，每一品种另做无状态的名称提问及单凭品种名辨作物。两种句式分别对照只给阶段、作物加阶段、物类观测众数和名称近邻。发现面板另对普通成熟组合、异例以及不变色牛油果分别检验。总计冻结 {r['prepared']:,} 题，实跑 {r['measured']:,} 题，{r['prepared']-r['measured']:,} 题保留未开封原因。发现面板双阶段均正确品种数（前者问法一、后者问法二）为 {'；'.join(counts)}。面板过门与相对最强基线增益（百分点）为 {modes}。同一作物内留出新品种和整科留出是两层不同的外推。

**反例与机理。** 同为梨，模型能辨认 Bartlett 和 Bosc 的作物种类。Bartlett 两种问法都能给出绿到黄；Bosc 参照棕到棕，却答黄到黄或绿到黄。Hass 和 Fuerte 都被辨为牛油果；Hass 典型绿到黑，两个问法均给绿到绿，Fuerte 的绿到绿则正确。Cavendish 的绿到黄只在其中一种问法两端都答对。这使得“答出了一般熟果色”与“对同一作物内的真实品种例外有额外预测”可以区分。B39 的原生定义 Aᵢ=SiLU(Gᵢ)Uᵢ，残差写入为 Aᵢ Wdown[:,i]。本轮完整保存实际输入末位置的 G/U/A 与前后残差。新增的熟度头、状态词到 B39 的中介、等幅阻断和恢复均无已验证因果边，旧常见照片绿灰组仍限于其原任务。优先在真实的后续年份预测上分开“以作物猜”和“按正确品种利用以往观察”；只有独立行为胜过冻结的作物/顺序基线，才沿状态和身份位置的注意力读写追踪 B39 与旁路。

**工程与审计。** 两阶段整层 3D 可选 17,408 个 MLP 单元、绿组或任意索引。核对 {qa['full_matched_visible_scalars']:,} 个实测整层数值和 {qa['group_matched_scalars']:,} 个通用视图数值、每题 token、原始自由回答和缺测。浏览器验收整层、U17407、手动 G/U/A、色标锁定及切换。SQLite 按 CGN 编号、牛油果编号或品种名检索原观测、试验号、时间预测、模型原题、所问阶段和原场行。统计预测另用 SQL 逐题验证可见历史和答案。Qwen 运行 {neural['run']}，{neural['items']} 件，回执 {neural['sha']}；时序运行 {ph['run']}，{ph['items']} 件，回执 {ph['sha']}。全部正式对象逐件下载核对 SHA-256，必需角色缺件为零，科学审查均为 {neural['evidence']}。CPU 方案初次本地校验未列外部观测层与实际执行参数，首次登记前修正，全部阈值保持冻结。另发现上一轮顺序审计回执虽能读回却缺 log；按同版来源在同机重跑，只补了带新时间标记的真实复算日志，8 件现已核对、缺件清零，修订回执 {prior['new']}。旧的逐属结果一致。清理记录见本轮 cleanup.json，正式程序由用户手工更新。

运行入口为 tests/gpt5/produce_state_colour.py、produce_colour_prior_year.py，均由 run_routine_test.py 调度。tests/gpt5_temp/verify_produce_state.py 核对逐题数值、两种回放与统计预测。正式中心首次逐件读回遇到一次连接超时；tests/gpt5_temp/readback_produce_state.py 仅下载已提交的同一清单，按对象校验 SHA-256 并保存断点。已实际从统一查询入口检索 Bartlett、Bosc、Hass、Cavendish、Keitt、CGN14487、hill 和 sweetbay，包含旧研究干预、双阶段原值和未运行芒果。

[本轮逐格结果](../../../tests/gpt5/result/produce_state_colour_v1/果实成熟状态与颜色-研究结果.md) · [果皮两状态原生 3D](../../../tests/gpt5/result/routine-work/{w.name}/paired-state-3d.html) · [按品种检索](../../../tests/gpt5/result/produce_state_colour_v1/produce-state.sqlite3)
"""
    append_record(text)
    print(header)

if __name__=='__main__':add(*(Path(p).resolve(strict=True) for p in sys.argv[1:3]))
