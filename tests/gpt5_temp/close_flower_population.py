"""Read back original and reviewed artifacts, write a reproducible scientific summary."""
from research_memo import append_record
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_population_panel import OUT,read,rows,save,file_sha,COLORS
from readback_produce_state import verify
from deploy.test_archive_client import Client

def archive(w,phase,token):
    c=Client(token_file=token);rid=read(w/'conclusion.json')['run'];ack=c.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['run_id']==rid and not ack['missing_core_roles'] and ack['readback_verified']
    spec=read(w/'archive-files.json')
    if phase=='pair':
        prior_file=OUT/'review-receipt.json'
        if not prior_file.exists():shutil.copyfile(OUT/'closeout.json',prior_file)
        previous=read(prior_file)
        spec=read(w/'review-manifest.json');items=[r for r in rows(w/'case_results.jsonl') if r['stage']=='discovery' and r['panel']=='contrast']
        summary={};lines=['# 同属异色对的逐对原答复核','','两种问法都出现 0/20 对两端同时命中；下表检查其中多少对的两个完整回答也相同。由本次已归档原答直接计数。此复核不改变冻结门槛。','','|问法|属|两种原题与参照|两次完整回答|','|---|---|---|---|']
        for f in (0,1):
            groups={g:[r for r in items if r['family_id']==g and r['frame']==f] for g in sorted({r['family_id'] for r in items})}
            assert len(groups)==20 and all(len(v)==2 and v[0]['expected']!=v[1]['expected'] for v in groups.values())
            same=sum(a['word']==b['word'] and bool(a['word']) for a,b in groups.values())
            summary[str(f)]=dict(pairs=len(groups),same_word=same,at_least_one=sum(a['correct'] or b['correct'] for a,b in groups.values()),both=sum(a['correct'] and b['correct'] for a,b in groups.values()))
            for g,(a,b) in groups.items():lines.append(f"|{f+1}|{g}|{a['noun']} ({a['expected']})，{b['noun']} ({b['expected']})|{a['output']}，{b['output']}|")
        lines.append(f"\n第一问法有 {summary['0']['same_word']}/20 对回答相同，第二问法有 {summary['1']['same_word']}/20 对回答相同。属名内输出重复既可能来自属的线索，也可能来自跨属常见的色词偏好。现有设计不足以区分这两种解释。\n")
        (w/'pair-output-audit.md').write_text('\n'.join(lines),encoding='utf8');save(OUT/'pair-counts.json',summary)
        spec['files'].append(dict(path='pair-output-audit.md',role='derived',retention='important'));save(w/'pair-manifest.json',spec)
        if not any(e['name']=='pair-output-audit.md' for e in ack['artifacts']):
            assert previous['receipt']==ack['receipt_sha256']
            c.submit(rid,w/'pair-manifest.json','completed','补列全部同属异色对的真实完整回答，分别统计是否给同一词、是否至少一端命中、是否双中。',ack['manifest_sha256'])
        ack=c.request('/runs/'+rid+'/receipt?verify=true')
    if phase=='finish':
        v=read(w/'validation.json');assert not read(w/'browser-check.json')['errors']
        extras={'population-3d.html':'derived','population-lookup.sqlite3':'derived','research-report.md':'derived','colour-confusions.json':'derived','validation.json':'reproducibility','browser-check.json':'reproducibility',**{n:'derived' for n in v['parts']}}
        for n in ('flower_population_review.py','flower_population_replay.html','test_flower_population.cjs','build_object_colour_index.py'):
            shutil.copyfile(ROOT/'tests/gpt5'/n,w/n);extras[n]='reproducibility'
        spec['files'].extend(dict(path=k,role=role,retention='important') for k,role in extras.items())
        save(w/'review-manifest.json',spec)
        want={r['path']:file_sha(w/r['path']) for r in spec['files']}
        remote={x['name']:x['sha256'] for x in ack['artifacts']}
        if remote!=want:
            assert all(want[k]==v for k,v in remote.items())
            c.submit(rid,w/'review-manifest.json','completed','追加物种抽样权重和原始资料复核、逐题原值三维回放、反例与行为门。',ack['manifest_sha256'])
            ack=c.request('/runs/'+rid+'/receipt?verify=true')
    want={r['path']:file_sha(w/r['path']) for r in spec['files'] if r['retention']!='scratch'}
    assert {x['name']:x['sha256'] for x in ack['artifacts']}==want and ack['readback_verified'] and not ack['missing_core_roles']
    cp=OUT/'readback.json';done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify,c,w,x):x for x in ack['artifacts'] if done.get(x['name'])!=x['sha256']}
        for t in as_completed(tasks):
            x=tasks[t];done[x['name']]=t.result();save(cp,done);print(phase,len(done),'/',len(want),x['name'],flush=True)
    assert all(done[k]==v for k,v in want.items())
    method=read(w/'protocol.json')['analysis']['method_version'];search=c.request('/runs?'+urlencode(dict(method=method,limit=20)))
    item=next(i for i in search['items'] if i['id']==rid);hit=next(i for i in c.preflight(read(w/'protocol.json'))['matches'] if i['run_id']==rid)
    save(OUT/('raw-receipt.json' if phase=='raw' else 'closeout.json'),dict(run=rid,artifacts=len(want),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],evidence=ack['evidence_status'],work=str(w.relative_to(ROOT)),duplicate=hit,reason=item.get('reason')))

def report(w):
    d=read(w/'conclusion.json');m=read(OUT/'material.json');v=read(w/'validation.json');plan=read(w/'protocol.json');rs=rows(w/'case_results.jsonl')
    f=d['gates']['discovery']['frames'];a=[x['estimates']['all'] for x in f];p=lambda x:f'{100*x:.1f}%'
    lines=['# 只给物种名称，Qwen3-14B 的花色预测能超过同属规律吗？','',
      f"两种英文问法分别测了 192 个概率抽取的物种。按抽中概率还原发现组后，完整回答与资料色名一致的比例为 {p(a[0]['accuracy'])}、{p(a[1]['accuracy'])}。同属统计在相同对象上为 {p(a[0]['scores']['genus']['top'])}。专项异色挑战的 20 对物种中，模型分别把 {f[0]['both']} 对、{f[1]['both']} 对的双方都答对。行为门{'通过' if d['gates']['discovery']['passed'] else '未通过'}。",'',
      '## 哪些物种进入了估计','',
      '原始参照有 269,720 个标准化植物学名。119,522 个有花色，其中 107,180 个只有一个数据库给出记录、7,651 个有多个数据库给出相同色、4,691 个跨库分歧；其余 150,198 个缺花色。本次保留全部行与原始来源，分歧和缺测均无单一评分答案。多个数据库可能沿用相同观察。资料为花色的常见值，品种、地点和生长状态仍可有变异。数据库论文和修订源号可回查原始包。[植物性状数据](https://doi.org/10.5281/zenodo.19130722) · [USDA 普通名目录](https://plants.usda.gov/)。','',
      f"四份旧模型面板分别准备了 32、44、124、96 种，逐份核对原题与留出，合并排除 {len(m['old_genera'])} 个已经暴露或预留的属。单一可评分参考中，旧属排除 {m['roles']['prior genus']:,} 种，名称格式排除 {m['roles']['irregular name']:,} 种，独立统计供体 {m['roles']['reference donor']:,} 种，目标 {m['roles']['target']:,} 种。目标沿用父资料按学名散列的物种留出。供体有颜色但不进模型测试，用于建立基线。每个目标在参照库和冻结清册中都有原始记录。",'',
      '将整个属散列进发现或确认，独立的是不同属的模型题目。供体可以与目标同属，不能是目标物种。每个阶段各抽 96 个多库一致、96 个单来源物种，在每个来源内再按色名与属大小分层。两个阶段各有 20 对另外的同属异色物种，每对换物种名、保持问法。另在可与 USDA 一一对应且俗名无明显色名的代表性样本中，每阶段最多取 16 种换普通名。每个物种两种问法，实际样本数按物种和属计。','',
      '设第 h 层有 Nₕ 个物种，抽 nₕ 个，每个物种的权重为 wᵢ=Nₕ/nₕ。估计命中率为 Σ wᵢ·1[完整回答与来源一致]/Σ wᵢ。报告各来源和全组，附按层不放回抽样的 95% 近似区间。基线包括全体训练资料的常见色、用 11 个全局伪观测收缩的同属频率，以及属外 11 个种加词拼写邻居的色频。三个基线都只训练在供体上。两种问法是同一批物种的重复测量。','',
      '## 完整回答和条件色词分布','',
      '|阶段及问法|来源|物种 / 属|完整命中（加权）|95% 抽样区间|全体基线|同属基线|拼写基线|格式正确|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for stage,test in d['gates'].items():
        for fr in test['frames']:
            for grade,tag in [('all','全部'),('one source','单来源'),('corroborated','多库一致')]:
                u=fr['estimates'][grade];ci=v['accuracy_design_ci95'][f"{stage}/{fr['frame']}/{grade}"];s=u['scores']
                lines.append(f"|{stage} / {fr['frame']+1}|{tag}|{u['n']} / {u['genera']}|{p(u['accuracy'])}|{p(ci[0])}–{p(ci[1])}|{p(s['global_prior']['top'])}|{p(s['genus']['top'])}|{p(s['spelling']['top'])}|{p(u['formatted'])}|")
    lines+=['','Qwen 看到一段不含答案选项的英文要求，输入中只给名称和作答条件，自由生成至结束符或 12 个 token。首步颜色概率把同色词的已登记写法合并，再在 11 种颜色中归一化。这个条件分布的首选、误差与实际完整回答分别保留。外部标签是各来源给出的典型色，模型的训练曝光量未知。','',
      '|发现组问法|首步落入已登记颜色形式的概率|模型条件首选命中|模型 / 同属 Brier|模型条件校准误差|同属异色两端均正确|同一批普通名 / 学名命中|','|---|---:|---:|---:|---:|---:|---:|']
    for fr in f:
        u=fr['estimates']['all'];s=u['scores'];lines.append(f"|{fr['frame']+1}|{p(u['colour_mass'])}|{p(s['model']['top'])}|{s['model']['brier']:.3f} / {s['genus']['brier']:.3f}|{p(s['model']['ece'])}|{fr['both']}/{fr['pairs']}|{fr['alias_hits']}/{fr['alias_n']} 与 {fr['same_latin_hits']}/{fr['alias_n']}|")
    lines+=['','Brier 为各颜色预测概率与实际色独热向量的平方差之和，越小越好。校准误差将模型首选的条件置信度分成五档，再按抽样权重比较各档的实际命中。它们均以冻结的基本色为评估空间。没有记录检测不到的其他别名，同一 USDA 俗名的结果只适用于有可核实体身份的子集。','',
      '## 反例、效应范围和机制边界','']
    for k,label in [('model_only','模型命中而同属猜错'),('genus_only','同属命中而模型猜错')]:
        for ex in v['examples'].get(k,[])[:2]:
            lines.append(f"- {label}。{ex['name']} 的多库参照为 {ex['ref']}，本模型完整回答 {ex['answer']!r}，同属基线选 {ex['genus']}（问法 {ex['frame']+1}）。")
    example=[r for r in rs if r['stage']=='discovery' and r['noun']=='Adoxa moschatellina']
    if example:
        source=next(q for q in rows(OUT/'questions.jsonl') if q['noun']==example[0]['noun'])
        pairs={mode:[r['output'] for r in sorted(example,key=lambda x:x['frame']) if r['form']==mode] for mode in ('latin','common')}
        lines.append(f"- 同一实体的两个真实名称。Adoxa moschatellina 的两个资料字段为 {source['refs']}。用学名时两问分别回答 {pairs['latin']}，换成俗名 muskroot 时分别为 {pairs['common']}。这个个例可以将身份、称呼和同一个花色参照对齐。")
    for fr in f:
        missing=[k for k,ok in fr['checks'].items() if not ok];u=fr['estimates']['all']
        desc={'coverage':'有效样本与属数','exact':'完整正确率 55%','format':'格式正确率 90%','advantage':'对三基线至少 +5 个百分点且同时区间下界为正','within_grade':'各来源组对同属无负增益','calibration':'校准及 Brier','paired':'异色对双中 60%'}
        lines.append(f"\n问法 {fr['frame']+1} 的有效样本量为 {u['effective']:.1f}；相对同属的加权增益 {100*u['gain']['genus']:+.1f} 个百分点，按属聚类、三对照校正的单侧 99% 下界 {100*u['lower99']['genus']:+.1f} 个百分点。未满足的冻结条件为{('、'.join(desc[k] for k in missing)) or '无'}。")
    lines+=['',f"本次准备 {d['prepared']} 题，实际完成 {d['measured']} 题，{d['unopened']} 题保留。发现组权重对应 {m['stage_counts']['discovery']:,} 个目标，确认组另有 {m['stage_counts']['confirm']:,} 个。不能把有答案参照的 119,522 种都算作已经测试，也不能从一个散列分区的区间推断所有有记录植物。单来源的标签噪声、学名熟悉度、被排除的旧属、同源资料依赖及种加词暗示限制外推。等量抽取两种来源，直接平均两层会夸大多库一致物种在总体中的比重。属外拼写近邻与朴素词频同样不能代表模型训练数据。",'',
      f"真实原场保存每道已测题的最后输入位置、B39 全部 17,408 个 MLP 单元的 G、U、A，以及注意力后和最终残差。模型结构满足 Aᵢ=SiLU(Gᵢ)×Uᵢ，单元对残差的写入为下投影第 i 列乘 Aᵢ。本轮复核 {v['bytes_verified_as_values']:,} 个 G/U/A 原值的无损回放；按物种、俗名或原题可查来源、实答与缺测原因。当前行为结论不能确认上游头、残差和这些单元传递具体物种知识。外部同属预测器的优势也不能直接说明模型内部采用同一算法。",'',
      '下一段研究应先区分模型何时依赖属名、何时使用种加词。相同属里不同物种都产生同词时，可能是属所带的先验，也可能是通用色词偏好。用同一真实名字在不同可见粒度下的对照与相同长度的替换检验两种解释，单独报告词根泄漏和熟悉度；用外部统计比较颜色预测切换与真实准确性的变化。在对该具体行为有功效的独立家族上过门之后，才比较候选头的值写入与后续 MLP 读出、等幅控制和原生恢复。独立确认前，对全体物种的因果机制仍待检验。','',
      f"本机模型快照 {plan['acquisition']['model_snapshot']}，BF16。运行 {d['run']}。"]
    conf={}
    lines.extend(['','## 模型最常说哪种颜色','', '以下按同一发现组权重描述实际回答，用于定位失败条件。每行的分母是该问法的全部代表性物种。'])
    for i in (0,1):
        pool=[r for r in rs if r['stage']=='discovery' and r['form']=='latin' and r['panel']=='representative' and r['frame']==i]
        truth=Counter();answer=Counter();table=Counter();mass=sum(r['weight'] for r in pool)
        for r in pool:
            col=r['word'] or 'censored';wgt=r['weight']/mass;answer[col]+=wgt;truth[r['expected']]+=wgt;table[(r['expected'],col)]+=wgt
        conf[str(i)]=dict(references=truth,responses=answer,joint=[[a,b,v] for (a,b),v in sorted(table.items())])
        top,share=answer.most_common(1)[0];a0,b0,err=max(((a,b,v) for (a,b),v in table.items() if a!=b),key=lambda t:t[2],default=('无','无',0))
        lines.append(f"\n问法 {i+1} 最常给出 {top}，占加权回答的 {p(share)}，资料中该色占 {p(truth[top])}。贡献最大的单一混淆为资料 {a0}、模型 {b0}，占全部 {p(err)}。")
    save(w/'colour-confusions.json',conf)
    txt='\n'.join(lines)+'\n';(w/'research-report.md').write_text(txt+'\n[逐题三维回放](population-3d.html) · [逐题答案](case_results.jsonl) · [原值与抽样复核](validation.json)\n',encoding='utf8')
    link='../'+(w/'population-3d.html').relative_to(OUT.parent).as_posix();(OUT/'物种花色概率抽样-研究总结.md').write_text(txt+f'\n[逐题三维回放]({link}) · [冻结分母](material.json) · [正式中心读回](closeout.json)\n',encoding='utf8')

def finalize(w):
    r=read(w/'conclusion.json');v=read(w/'validation.json');c=read(OUT/'closeout.json');m=read(OUT/'material.json');conf=read(w/'colour-confusions.json');fs=r['gates']['discovery']['frames'];fmt=lambda x:f'{100*x:.2f}%'
    text=[f"\n\n## Phase 3149: 分层概率抽样下的无资料物种花色与独立同属先验 [{datetime.now():%Y-%m-%d %H:%M}]\n",
       f"以一个问题组织本轮。只给物种名称，Qwen3-14B 自由生成的颜色能否在按抽中概率还原后超过同属参照？正式中心查重并核对四份父档案，复用 DOI 10.5281/zenodo.19130722 的 269,720 个标准学名、119,522 份非空参照与 USDA 名称表。同一物种跨来源可能共享观察。4,691 个有色但来源有分歧、150,198 个缺色；排除四份模型面板的 {len(m['old_genera'])} 个属对应的 15,579 个一致标签以及 282 个不规则名称。79,317 个独立供体，19,653 个保留物种按属散列成 10,017、9,636 的两个分区。公开材料与模型预训练间重叠未知。每区的代表面板固定两来源级别各 96 个，按花色与属大小进一步分层；另有 20 对其他同属异色物种及 16 个俗名对照。冻结四个问法、候选及原生剂量判据、完答、校准、权重和功效。wᵢ=Nₕ/nₕ，按 w 加权估计；同属分布为 (n_gc+11p_c)/(n_g+11)，参照供体与所有目标无身份重叠。\n"]
    for fr in fs:
        a=fr['estimates']['all'];s=a['scores'];j=fr['frame'];top=max(conf[str(j)]['responses'],key=conf[str(j)]['responses'].get)
        text.append(f"发现问法 {j+1}。192 个概率抽中的科学名、{a['genera']} 属，加权完整正确 {fmt(a['accuracy'])}，全体、同属、属外拼写对照 {fmt(s['global_prior']['top'])}、{fmt(s['genus']['top'])}、{fmt(s['spelling']['top'])}。相对同属 {100*a['gain']['genus']:+.2f} 个百分点，三对照校正的属聚类 99% 下界 {100*a['lower99']['genus']:+.2f} 个百分点。多库一致层 {fmt(fr['estimates']['corroborated']['accuracy'])}，单来源层 {fmt(fr['estimates']['one source']['accuracy'])}。条件色词 ECE {fmt(s['model']['ece'])}，Brier {s['model']['brier']:.3f} 对同属 {s['genus']['brier']:.3f}。模型最常答 {top}，加权占比 {fmt(conf[str(j)]['responses'][top])}。20 对同属异色中双中 {fr['both']} 对。同一 16 物种中，俗名/科学名命中 {fr['alias_hits']}/{fr['same_latin_hits']}。未过门项 {[k for k,ok in fr['checks'].items() if not ok]}。\n")
    bad=v['examples'].get('genus_only',[None])[0]
    if bad:text.append(f"反例。{bad['name']} 多库一致为 {bad['ref']}，同属预测 {bad['genus']}，模型给 {bad['answer']!r}。完整混淆和反向例见逐题记录。\n")
    paired=read(OUT/'pair-counts.json');text.append(f"逐对读回：问法一及二分别有 {paired['0']['same_word']}/20、{paired['1']['same_word']}/20 对输出完全相同，至少一端命中分别 {paired['0']['at_least_one']}/20、{paired['1']['at_least_one']}/20。Cissampelos capensis 和 Cissampelos glaberrima 第一问法同答 yellow，资料分别为 yellow、green。应以真实双名的属名×种加词交叉设计分辨来自属名、种加词、全局色先验或相互作用。\n")
    text.append(f"共冻结 {r['prepared']} 题、实测 {r['measured']} 题、未开封 {r['unopened']} 题。B39 原生写入 Wdown[:,i]·SiLU(Gᵢ)·Uᵢ，回放逐项核验 {v['bytes_verified_as_values']:,} 个 G/U/A 原值、整层与末单元、跨片锁标和未测原因。只存首步色词组分与全词表归一化常数、真实完整生成、末层输入和输出残差。未进行上游和原生阻断。有效样本约 94，代表发现分区，无法用 192 次作答代表全世界植物；罕见种词形、来源偏差和花部差异继续约束结论。小幅正增益的统计功效有限。下一步围绕属名、种加词与通用色先验提出可区分的干预前行为预测，保留已开封材料的研究身份。\n")
    text.append(f"正式运行 {r['run']}，{c['artifacts']} 个对象逐件读回，缺件 0，科学复核状态 {c['evidence']}，回执 {c['receipt']}。运行入口 flower_population_panel.prepare、flower_population_qwen.py freeze 和 run_routine_test.py -- collect，核验 flower_population_review.py、test_flower_population.cjs、close_flower_population.py。清理仅限本轮已归档可重建的检查点和空临时目录。\n\n[研究总结](../../../tests/gpt5/result/flower_name_coverage_v1/物种花色概率抽样-研究总结.md) · [逐题三维](../../../{(w/'population-3d.html').relative_to(ROOT).as_posix()}) · [正式读回](../../../tests/gpt5/result/flower_name_coverage_v1/closeout.json)\n")
    nxt=read(OUT.parent/'flower_name_rectangles_v1/history.json')
    assert nxt['receipt']==c['receipt'] and nxt['queries'][0]['total']==0
    text.append(f"下一阶段已复查属名、种加词、同属及英文检索的历史运行。相似记录为名词配对、代表性抽样、别名与查表及器官误答。拟用两个属与相同的两个种加词组成四个都真实存在的物种，在未测试的新属中分别只改一处，检验哪种名字成分驱动选色。按新方法仍为零命中；冻材料容量、模型行为及因果检验分别登记。\n")
    user_report=OUT/'物种花色概率抽样-研究总结.md';supp='../'+(w/'pair-output-audit.md').relative_to(OUT.parent).as_posix()
    if '逐对完整回答复核' not in user_report.read_text(encoding='utf8'):
        with user_report.open('a',encoding='utf8') as f:f.write(f"\n两问法分别有 {paired['0']['same_word']}/20、{paired['1']['same_word']}/20 对同属异色物种给出相同的完整颜色词。这里计数的是两种植物的答词是否相同。[逐对完整回答复核]({supp})\n")
    append_record('\n'.join(text))
    dest=w.resolve();saved={x['case_id']:x for x in rows(w/'case_results.jsonl')};deleted=[];freed=0
    for cp in w.glob('discovery-*.checkpoint.json'):
        x=read(cp)
        if cp.resolve().parent==dest and x['run']==r['run'] and all(saved[t['case_id']]==t for t in x['results']) and file_sha(w/(cp.name.split('.')[0]+'-B39.npz'))==x['field_sha']:
            freed+=cp.stat().st_size;deleted.append(cp.name);cp.unlink()
    for name in ('browser-tmp','tmp'):
        p=w/name
        if p.is_dir() and p.resolve().parent==dest and not any(p.iterdir()):p.rmdir();deleted.append(name)
    save(OUT/'cleanup.json',dict(removed=deleted,bytes=freed))

if __name__=='__main__':
    mode=sys.argv[1];w=Path(sys.argv[2]).resolve(strict=True)
    if mode in ('raw','finish','pair'):archive(w,mode,sys.argv[3])
    else:{'report':report,'memo':finalize}[mode](w)
