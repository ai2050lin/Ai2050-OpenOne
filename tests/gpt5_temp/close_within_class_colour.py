from research_memo import append_record
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from within_class_colour import OUT,SOURCE,METHOD,read,save,rows,file_sha
from readback_produce_state import verify
from deploy.test_archive_client import Client
from urllib.parse import urlencode

def report():
    d=read(OUT/'conclusion.json');m=read(OUT/'matching-before-outcomes.json');v=read(OUT/'validation.json')
    panels=d['panels']['discovery'];items=rows(OUT/'case_results.jsonl')
    lines=['# 只给实物名称时，同类之内的身份能提供多少颜色信息？','',
    '在同一上位类别内调换两种物品的预测，模型对真实照片颜色的命中会下降。恢复正确名称后，两种问法的命中分别回升 8.96、9.49 个百分点。然而，同批训练照片的上位类常见色依然给出了更准确的预测。当前证据支持物名影响模型的选色倾向。追踪具体物品的颜色知识，还需要固定物体部位、状态及身份的独立材料。','',
    '## 已有材料怎样复用','',
    '原始调查曾测 1,106 个照片词义，每个词义给 Qwen3-14B 两种英文续写。此次新增的是同一直接上位类别内的交换实验。模型只见物名和普通外观的提问。检验用人类照片标注，保留多色。冻结方案沿用原调查按整张照片划分的五分之一留出，识别具体词义、配对、选择严格样本和训练各基线都只使用词典、题目或训练照片。原语料及旧调查结果已经公开和分析过，新设置属于回顾性复算。','',
    '从 Princeton WordNet 3.0 精确连接词义，要求题面名称确为该词义的词条，而且只有一个直接上位类。例如 clay 与 mud 同属 soil。956 个词义满足所设条件。其余 150 个中，有 77 个缺唯一普通父类，56 个题面名称与该词义的词条对不上，15 个训练照片数不足，2 个含颜色线索。若两个词义共用相同题面名，也将排除。','',
    '在 653 个有合格词义的上位类内，保留训练照片数、词义标注频次（加一）相差至多四倍且两问法物名 token 数各至多相差一的配对。每个上位类只取一对。若两个子类训练照片的主色不同、各自主色占比至少 45% 且领先第二名至少 10 个百分点，优先选入严格面板。总共配到 100 对，其中 23 对为严格面板。散列分组在新指标打分前冻结。发现 51 对，其中严格 12 对；保留 49 对，其中严格 11 对。发现材料的 102 个物名、204 道原题关联 5,319 张留出照片、8,693 个图内对象。','',
    '照片标注和词义体系分别来自 [Visual Genome](https://visualgenome.org/api/v0) 和 [Princeton WordNet](https://wordnet.princeton.edu/documentation/wndb5wn)。每张照片原有的图像、对象编号和色名都在逐实例文件中；工作区复用已归档标注，未重新做图像识别。','',
    '## 配对检验结果','',
    '对每个物名，取十一种色词中分数最高的词，与留出实例核对。若实例有 k 个标注色，命中其中一个得 1/k。先平均每个子类，再平均一对和各个上位类。兄弟物名对照直接把同一问法下另一个物名的色词预测用于当前照片。上位类对照使用该上位类训练照片的众数；拼写预测把物名字符三元组与其他训练物名比较；细物类频率使用带平滑的本子类训练照片统计。后面三种方法能接触标注过的训练照片，模型只收到名称。','',
    '|面板及问法|有足够照片的独立对|本物名选色|换成近类物名|上位类常见色|拼写预测|本子类照片频率|模型全词表首 token|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for kind in ('all','strict'):
        for f in (0,1):
            p=panels[str(f)+'/'+kind];h=p['hit']
            lines.append('|'+('全部匹配' if kind=='all' else '严格异色')+f"／{f+1}|{p['pairs']}|"+'|'.join(f"{100*h[key]:.2f}%" for key in ('own','sister','parent','spelling','photo_identity','unrestricted'))+'|')
    lines+=['','每个成员至少需要五张留出照片。48 对能进入总体比较，10 对能进入严格比较，对应 5,280 与 951 张不同的留出照片。严格比较是总体的一部分。若颜色在照片中确实随具体子类而变，本子类训练频率可以明显改善预测。它在严格面板达到 61.00%，显示这批照片中有可利用的身份信息。','',
    '严格面板中，本物名相对配对物名分别改善 15.15、21.65 个百分点；逐上位类重采样的 99% 区间分别为 [2.55, 34.64]、[3.00, 44.21] 个百分点。相对上位类常见色则分别落后 8.84、11.64 个百分点。相对拼写预测的点估计为 +2.64、−0.16 个百分点，两问法区间均跨零。完整区间同时按上位类和照片聚类报告。两种单独聚类不能排除同来源拍摄者或词义亲缘等额外相关性。','',
    '## 一个正例能说明什么，一个反例排除了什么','',
    '- 在第一种问法，lamb 的自由首词为 white。把它用于 lamb 照片，命中份额约 71.6%；把配对的 calf 在十一色中的首选 brown 用于相同照片，只有约 1.9%。反方向上，calf 自身的 brown 约 29.5%，换用 white 反而约 38.6%。不能从 lamb 这个正例推出整对都获得了额外知识。',
    '- clay 在第一问法的全词表首 token 是冒号，十一色里最倾向 gray。对应 17 张留出照片的 17 个标注实例中，没有一个带 gray。近类 mud 首词就是 brown，在它自己的留出照片上命中份额约 72.7%。强制模型在色词中排名，与它实际开始怎样回答，都可以逐题查看。',
    '- WordNet 中 pineapple.n.01 指菠萝植株，未标部位的英文 pineapple 也可能让人或模型想到果实。即使色词恰好符合照片，仍缺少独立的部位控制。另有 melon 仅两张留出照片，其与 berry 的配对保留在逐题档案但未进入门槛统计。','',
    '## 门槛、神经元与下一步','',
    '原定每组至少需要 24 个严格上位类，每问法需至少 60% 的配对在不限制词表时两个答案首词都命中各自训练主色，且本物名对三个基线均有超过五个百分点的可靠增益。发现组只有 10 个严格可评估对，两问法分别只有 1/10、3/10 对两个首词都命中。严格行为门未过。49 对保留组的新增身份交换指标未计算，模型推理、激活干预和完整自由生成均未新增。原问法只存首 token，无法判定一个先输出冒号的回答最后会给什么色。','',
    '回放将同一道题对齐到真实末输入位置的 B26/H36 全部 128 通道、B36 八个和 B39 四个已采单元的 G、U、A。数值来自旧运行，只能解释“测到了什么”。本轮结论限于物类名造成的选色变化；个体实物、稳定部位和完整因果路径仍待独立研究。','',
    '下一阶段优先找物体部位与版本可固定、真实身份有独立公开依据的材料。一个可查重的例子是实体旗帜正面靠旗杆一侧上角，先对齐历史图册与另一份可核查图样，保留改版、异名、多色边界及采样坐标，再检验只给身份能否胜过同型设计先验。只有可用身份、设计家族和句式足够且完整无提示生成过门，才比较内部身份信号与单纯的色词读出。','',
    f"正式运行 {d['run']}。复算保留 {v['native']} 道原题的真实部件值，可在[三维回放](sibling-colour-3d.html)、[逐题结果](case_results.jsonl)和[物名检索库](sibling-colour.sqlite3)回查。"]
    (OUT/'同类物名与照片颜色-研究总结.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def finish(token):
    d=read(OUT/'conclusion.json');rid=d['run']
    assert not read(OUT/'browser-check.json')['errors']
    files={'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','output.log':'log','preflight.json':'reproducibility','formal-search.json':'reproducibility','matching-before-outcomes.json':'reproducibility','held-image-evidence.tsv.gz':'evidence','discovery-native.npz':'native_field','wordnet-license.txt':'reproducibility','wordnet.zip':'reproducibility','sibling-colour-3d.html':'derived','sibling-colour.sqlite3':'derived','validation.json':'reproducibility','browser-check.json':'reproducibility','同类物名与照片颜色-研究总结.md':'derived'}
    # Keep portable ASCII archive names for all centre clients.
    shutil.copyfile(OUT/'同类物名与照片颜色-研究总结.md',OUT/'report.md');files['report.md']=files.pop('同类物名与照片颜色-研究总结.md')
    for n in ('within_class_colour_review.py','within_class_colour_replay.html','test_within_class_colour.cjs','build_object_colour_index.py'):
        shutil.copyfile(ROOT/'tests/gpt5'/n,OUT/n);files[n]='reproducibility'
    save(OUT/'manifest.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core' if r in ('script','protocol','questions','case_results','results','log','reproducibility') else 'important') for n,r in files.items()]))
    client=Client(token_file=token)
    ack=client.submit(rid,OUT/'manifest.json','completed','同类内部物名交换确实降低留出照片的颜色命中，严格总体行为和容量未过；保留 49 个父类的交换指标。')
    ack=client.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
    expected={n:file_sha(OUT/n) for n in files};assert expected=={a['name']:a['sha256'] for a in ack['artifacts']}
    done=read(OUT/'readback.json') if (OUT/'readback.json').exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify,client,OUT,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for fut in as_completed(tasks):
            a=tasks[fut];done[a['name']]=fut.result();save(OUT/'readback.json',done);print(len(done),'/',len(files),a['name'],flush=True)
    assert done==expected
    query=client.request('/runs?'+urlencode({'method':METHOD,'limit':10}));assert query['total']==1 and query['items'][0]['id']==rid
    check=client.preflight(read(OUT/'protocol.json'));hit=next(s for s in check['matches'] if s['run_id']==rid)
    assert hit['suggestion']=='reuse_results' and hit['new_validation']==query['items'][0]['reason']
    close=dict(run=rid,receipt=ack['receipt_sha256'],items=len(expected),missing=ack['missing_core_roles'],evidence=ack['evidence_status'],dedup=hit)
    save(OUT/'closeout.json',close);print(close,flush=True)

def memo():
    d=read(OUT/'conclusion.json');ack=read(OUT/'closeout.json');title='## Phase 3147: 只给实物名称，同类之内的身份能否提高照片颜色预测'
    snippet=(OUT/'report.md').read_text(encoding='utf8').split('## 已有材料怎样复用')[0].split('\n\n')[1]
    text=f'''

{title} [{datetime.now():%Y-%m-%d %H:%M}]

{snippet}

本机 CPU 复用了 Qwen3-14B 同一 BF16 快照的 3,254 道已采原题。正式中心先核对两份父运行与核心产物哈希，再以 analysis_only 登记。首份预检误将本轮派生视图列为父档案必需输入，在正式登记与计算前修正为实际需要的原生字段。冻结对象配对、阈值、别名及可见性规则、照片/上位类不确定性口径与反例处理。无需重新运行模型。

1,106 个已有照片词义中，956 个通过词义、名称、颜色线索与训练照片数检查，属于 653 个直接上位类。对照片与词典熟悉度代理作四倍内匹配、物名跨度相差至多一 token，每类取一对；符合条件有 100 对，23 对训练主色明确且不同。按严格与其他分层冻结 51 个发现组、49 个保留组。先固定匹配，再读取本次成绩。发现 204 道原题，5,319 张留出照片，8,693 个带颜色标注的实物实例。原数据已被本项目与外界使用，本次新设分组按回顾性比较记账。

对物名 s 和照片 i 的实例，若其色名集合为 Cᵢ，预测色为 c，则得分为 1[c∈Cᵢ]/|Cᵢ|。先平均每个物类的实例，再平均配对双方，最后平均上位类。对照为用相同问法中近类物名的预测代替本名、上位类训练照片众数、排除配对双方的字符三元组邻近词训练分布，以及本子类照片训练频率。分开报告十一色中的首选与全词表首 token。

48 个照片数过门的父类，两问法本物名相对近类词的增益为 +8.96、+9.49 个百分点，但相对上位类先验为 −8.03、−10.51 个百分点。严格异色对有 10 个可参评，第一、二问法十一色受限命中 32.49%、29.69%，换用近类预测为 17.34%、8.05%；上位类 41.33%，拼写 29.85%，子类自身训练照片频率 61.00%。实际自由首 token 命中份额为 24.79%、22.90%。两种问法仅 1/10、3/10 个严格对的两个首词同时命中各自训练主色，低于冻结的 60%，同时独立对数不足 24。未进行保留 49 个父类的新指标分析、新生成或头、MLP 干预。复核了每张图、对象与每个预测的实物标注，浏览器核对 128 个通道的末端、B39 G/U/A、多物名共用色标和缺测。首次中心查重与事后同方法检索的新增验证理由均保存。

反例为 clay 第一问法实际先输出冒号，十一色首选为灰，17 个留出实例均无灰。近义或同类的统计相关性仍不能定位颜色知识储存。pineapple 的词义条目指植株，而同一物名可以被理解为果实；照片和未指定器官的提问未消除这个差异。下一阶段以同一部位、相同版本可客观核对的实体品类区分身份知识与类别先验，先查重和估计整族留出功效，再决定本地完整生成与机制干预。已有关联头和单元的高亮继续作为观察值。

正式运行 {d['run']}，{ack['items']} 件正式对象逐件读取核验，缺件 {len(ack['missing'])}，回执 {ack['receipt']}，证据状态 {ack['evidence']}。脚本为 within_class_colour.py prepare / analyze，复核为 within_class_colour_review.py、test_within_class_colour.cjs 和 close_within_class_colour.py。保留冻结材料、真实原场、索引、报告及回执，只清理本轮浏览器生成的空目录。

[研究总结](../../../tests/gpt5/result/within_class_color_v1/同类物名与照片颜色-研究总结.md) · [同类实物的颜色 3D](../../../tests/gpt5/result/within_class_color_v1/sibling-colour-3d.html) · [归档与查重回执](../../../tests/gpt5/result/within_class_color_v1/closeout.json)
'''
    append_record(text)
    temp=OUT/'browser-tmp';cleaned=[]
    if temp.is_dir() and temp.resolve().parent==OUT.resolve() and not any(temp.iterdir()):
        temp.rmdir();cleaned.append('browser-tmp')
    save(OUT/'cleanup.json',dict(removed_empty=cleaned,removed_file_bytes=0))

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    if sys.argv[1]=='finish':finish(sys.argv[2])
    if sys.argv[1]=='memo':memo()
