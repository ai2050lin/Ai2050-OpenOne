import json
import shutil
import sys
from io import StringIO
from contextlib import redirect_stdout
from close_sibling_capacity import common_roles,publish,finish
from colour_request_join import OUT,WHY,TITLE,read,lines
from colour_request_join_view import PAGE
from build_object_colour_index import lookup

def report():
    s=read(OUT/'conclusion.json');recover=read(OUT/'source-recovery.json');b=read(OUT/'browser.json');h=read(OUT/'history.json')
    assert recover['all_rows']==recover['unique_inputs']==b['rows']==766 and s['pairs_upper_bound']==0
    assert s['fork_pairs']==s['name_equal_all']==248 and s['per_source']['plant']['both_names_correct']==7
    doc=['# '+TITLE,'','同一个具体物名能否先引出颜色，再按后面的请求选用？本轮只联结已公开的原题、完整生成、图像标注词义、植物分类名与原生分片。用两个词形指向同一个实物，可以检查是否只认字面；用同类异色物体，可以检查是否只猜类别常见色；到请求词才分叉的颜色题和其他属性题，才能区分何时用到颜色。三项须在相同的身份与部位成立。',
      '',f"中心检索本方法命中 {h['queries'][0]['total']} 条。“近类异色”有 3 条，“颜色或形状”1 条。初步核对 {len(h['records'])} 份正式回执及原题哈希。另沿 3216 的 old-source.json 追到 3215 的五水硫酸铜四道原题。两种复用状态按原运行、分片和行号去重，共 {recover['unique_inputs']} 个不同实际输入；没有新增 Qwen 前向。相关原档均已技术归档、科学待审。私有逐题检索有预算遗漏，此结论只限定于本轮核验的材料。Phase 3527 是方法回顾，按其引用追到实测原档。",
      '','## 同一物名后才换请求，能比较到哪里','',
      '124 个物体身份、两种题框，共 248 对颜色／形状请求。每对的实际输入长度相同，物名结束后才出现唯一不同的 token。按原生 BF16 位模式对比，248/248 对在物名末的嵌入、B20 写入前和写入后残差、B20 写入量以及 B39 块后残差均逐维相同。每个向量为 5,120 维。因果遮罩决定此前缀看不到将来的请求；数值一致验证可用于对照，无法证明当时已取出颜色。139/248 对两臂均在原生成预算内结束；3194 为 104/208，3195 为 35/40。其余保留原词元和截断。形状题即使正常结束，也可能答物类或容器。',
      '','## 两份证据实际交在哪里','',
      '|已有证据|本次逐身份联结|留下的缺口|','|---|---|---|',
      '|照片中同一词义有两个真实用名|五个身份有一个词形命中请求原题，包括 ketchup、taxi、wedding dress、baseball glove 和 remote control。五个的第二名称都缺相应请求原题。|其中 baseball glove 和 remote control 的照片主色不稳定，wedding dress 的一个图像划分样本不足。仅词形相同也不能保证所问部位相同。|',
      '|植物双名和完整作答|八十个已曝光发现身份中，51 个在本次核对的模型原题中有至少两个名称。七种在同一原运行的两种名称、两种问法下都答对。|七种所属七个植物科。它们的实测名称都没有匹配到核验范围内的同前缀颜色／形状题；这些阳性属于花部，不能与整物体的照片色直接合并。|',
      '|两种铜化合物的双标识|名称和化学式、两种说法共八个原答。五水硫酸铜四答 Blue，氧化铜四答 Black。来源追踪取回四个旧样本，八题只计一个相近物对。|这些原题没有同一前缀的其他属性请求，化学式还包含成分线索。|',
      '','同属车辆的两个名称也需要逐项核对实物资料。例如 taxi 与 taxicab 有同一词义和稳定黄色的照片资料；第一种原问法答 Yellow，形状答 Car。备选 limo／limousine 虽有两个名称，原照片记录没有跨划分稳定色。ketchup 的颜色答 Red，形状答 Bottle，提示模型可能把内容物和容器的属性混用；另一个长问法两臂均截断。红色回答本身不能证明模型为同一实物形成了形状和颜色两种表示。',
      '','按源材料内部的同类、不同参照色分组，甚至先放宽到只要求两物各有双名且两个词形均出现在请求题里，可组成的物对上界仍为 0；冻结门为 24 个独立物对。这限制了用现有公开原题比较两条路径的可行性。七个花色正例、248 对前缀与末层绿灰选词实验各自仍成立。发现性回查没有产生新的未见家族，也没有测试储存位置、注意力阻断和因果恢复。',
      '','## 下一项只补什么','',
      '先查找能补同一实物第二个用名的独立来源。THINGSplus 发布了人类对物体图像的实际命名，并区分了拼写校正和概念归并。可在中心查重后，以概念标识和跨图的实际用名为起点，同已有典型色群体调查匹配；保留误认、上下位词、部位、色名泄漏和类内多色。人类命名只作身份依据，该表不用作物体颜色真值。优先查能在看模型输出前配成近类异色的独立家族；若没有足够的真实参照，停止本支并保留逐项缺件。若条件齐全，再冻结此前未使用家族的最小补测，区分早期写入和提问后回读。[THINGSplus 原始研究](https://doi.org/10.3758/s13428-023-02110-8)',
      '',f"本轮 3D 可按物名检索全部 {b['rows']} 条原题。逐题核对存入页面的坐标、token、原答和来源，浏览器跨 {len(b['sources'])} 个原运行面板点选 {b['clicked']} 道，检查色标锁定和缺测。每个保存边界展示原生坐标 0、1257、5119；这三个坐标用于复核。全部 5,120 维的比较基于父分片，索引列出原 SHA 与行号。选择未采集的门控显示缺测。",
      '','[原题与 3D](物品原值-3D.html) · [逐题输入、词元、回答和原场地址](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

def archive(token):
    report();roles=common_roles()
    for n in ['request-forks.jsonl','identity-crosswalk.jsonl','source-recovery.json']:roles[n]='evidence'
    for name in ('close_colour_request_join.py','research_memo.py'):
        shutil.copyfile(__import__('pathlib').Path(__file__).with_name(name),OUT/name);roles[name]='reproducibility'
    publish(OUT,WHY,roles,['colour_request_join.py','colour_request_join_score.py','colour_request_join_bridge.py','colour_request_join_view.py',
            'test_colour_request_join.cjs','build_object_colour_index.py'],token)

def complete():
    for name in ('ketchup','taxi','copper(II) sulfate pentahydrate'):
        rows=[v for v in lines(OUT/'case_results.jsonl') if v['name'].casefold()==name.casefold()]
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        hits=[json.loads(line) for line in out.getvalue().splitlines() if TITLE in line]
        assert rows and {r['case_id'] for r in rows}=={r['case'] for r in hits}
    finish(OUT,OUT,3224,TITLE,PAGE)

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
