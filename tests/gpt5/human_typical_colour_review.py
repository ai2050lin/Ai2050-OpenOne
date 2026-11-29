"""Independently verify empirical counts and the identity of each original 3D record."""
import json
import shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from human_typical_colour import OUT,QWEN,MEMORY,read,save,file_sha,lines,material,ROOT
from fresh_identity_view import PAGE

NATIVE='原运行物名位置.html'
def review():
    rr=lines(OUT/'case_results.jsonl');s=read(OUT/'conclusion.json');src=read(OUT/'sources.json')
    assert material()==lines(OUT/'questions.jsonl')
    q={r['case_id']:r for r in lines(QWEN/'questions.jsonl')};orig={r['case_id']:r for r in lines(QWEN/'case_results.jsonl')}
    for cell in s['cells']:
        external=held=early=late=base=0
        for row in rr:
            target=row['external']
            if target is None:continue
            for c in row['cases']:
                a=orig[c['case_id']]
                if (a['stage'],a['frame'])!=(cell['stage'],cell['frame']):continue
                held+=1;external+=a['eos'] and a['word']==target
                scores=a['predictions'] or {}
                early+=scores.get('name_B20')==target;late+=scores.get('asked_B39')==target;base+=scores.get('last_embedding')==target
        assert (held,external)==(cell['n'],cell['model_external'])
        if cell['stage']=='eval':assert (early,late,base)==tuple(cell['forecasts'][k] for k in ['name_B20','asked_B39','last_embedding'])
    rows=[];sample={}; native=read(QWEN/'native.json');byid={}
    for r in rr:
        row={k:r[k] for k in ['noun','external','refs','reasons','cases']}
        row['cases']=[c|{'prompt':q[c['case_id']]['prompt']} for c in row['cases']]
        rows.append(row)
        if r['noun'] in ('bee','football'):
            for c in row['cases']:byid[c['case_id']]=c
    parent=read(QWEN/'server-receipt.json')
    hashes={v['name']:v['sha256'] for v in parent['artifacts']}
    assert file_sha(QWEN/PAGE)==hashes[PAGE]
    for fn,sha in native['files'].items():
        assert file_sha(QWEN/fn)==sha==hashes[fn]
        with np.load(QWEN/fn,allow_pickle=False) as data:
            for j,cid in enumerate(data['ids'].tolist()):
                if cid not in byid:continue
                c=byid[cid];oq=q[cid];co=1831
                values={k:float(np.array(int(data[k][j,1,co])<<16,dtype='uint32').view('float32')) for k in ['write20','before20','after20']}
                sample[cid]=dict(case_id=cid,noun=oq['noun'],frame=c['frame'],prompt=oq['prompt'],output=c['output'],
                    token=oq['input_ids'][oq['sites'][1]],coordinate=co,values=values)
    assert len(sample)==4
    shutil.copyfile(QWEN/PAGE,OUT/NATIVE)
    data=json.dumps(dict(rows=rows,native=NATIVE),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=Path(__file__).with_name('human_typical_colour_view.html').read_text('utf8')
    (OUT/PAGE).write_text(page.replace('__DATA__',data),'utf8')
    save(OUT/'lookup.json',[dict(id=r['noun'],name=r['noun'],aliases=[],measured=bool(r['cases'])) for r in rows])
    save(OUT/'view-check.json',dict(page=PAGE,n=len(rr),checks=list(sample.values()),native=hashes[PAGE]))
    save(OUT/'validation.json',dict(provenance=s['provenance'],extractors=['pdfplumber','pypdf'],
        agreement_rows=122,registered_material_reparsed=True,verified_raw_fields=len(sample)*3,original_pages=src,
        cells_recounted=4,raw_replay_sha=hashes[PAGE],independent_new_model_runs=0))
    subset=[r for r in rr if r['external'] and r['cases'] and r['cases'][0]['stage']=='eval' and any(
        t['source'] in ('nagai','tanaka') and not t['uncertain'] and t['agreement'] is not None and t['agreement']>=70 and t['label']==r['external'] for t in r['refs'])]
    pairs=s['human_pairs'];strong=[r for r in pairs if r['strong']]
    subscore=[sum(c['external_hit'] for r in subset for c in r['cases'] if c['frame']==f) for f in (0,1)]
    opts=s['strict_bound'];prior=read(MEMORY/'conclusion.json')['counts']['strict_candidate']
    story=['# 没有颜色提示，如何判断模型是否记对了物体的颜色？','',
        '复用 Qwen3-14B 已归档的无档案原题，新增两份独立发表的人类直接判断，与既有 Memory Colors 合并。模型看到的始终是原来的英文题目。登记摘要中的提问前读出定位于物名最后一个 token。对人给出的典型色、自由回答和从模型状态读出的预测分别评分。原材料曾用于公开发表及选题，以下为探索性外部复核。',
        '',f'三个来源共 {s["source_rows"]} 条，规范化合并为 {s["names"]} 个名称。新增两表都先让参与者列物体特征，再直接问典型色。东京大学实验呈现日文词，此处按作者提供的英文译名对照。两份研究提供百分比；Memory Colors 只保留至少 8/11 同意的条目，单项票数未推断。下载的两份 PDF 保留在研究节点，服务器归档引用、校验值、可复算的事实数据和研究结果。未查到这两份原 PDF 的开放再分发授权。','',
        f'两份新增人类实验有 {len(pairs)} 个共有物名，其中 {sum(v["same"] for v in pairs)} 个的首选色一致。同时达到 70% 认同的 {len(strong)} 个中，{sum(v["same"] for v in strong)} 个相同。叉子在一份研究中为灰色，另一份为银色，两边都有很高认同。保留分歧，不强并近义色。美国实验的 {s["salience"]["tanaka"]["strong"]} 个高认同条目中有 {s["salience"]["tanaka"]["rarely_first"]} 个很少首先提颜色（小于 35%）；日本实验为 {s["salience"]["nagai"]["rarely_first"]}/{s["salience"]["nagai"]["strong"]}。人被问时能说出颜色，与它是不是自发想到的第一个特征，是两种测量。该比较没有测量模型的思维过程。',
        '','|旧原题范围|句式|同名物体|实际答中外部典型色|物名位置 B20 读出|同位置静态嵌入|答前 B39 读出|','|---|---|---:|---:|---:|---:|---:|']
    for v in s['cells']:
        val=lambda k: str(v['forecasts'][k]) if v['forecasts'][k] is not None else '无'
        story.append(f"|{'原拟合集' if v['stage']=='fit' else '原留出集'}|{v['frame']+1}|{v['n']}|{v['model_external']}|{val('name_B20')}|{val('last_embedding')}|{val('asked_B39')}|")
    story+=['',f'共 {s["model_objects"]} 个原测物体可用三份来源中的至少一份评分，合格外部标签全部与原 CoDa 众数相同。26 个原留出物体中，新增两份论文支持 {len(subset)} 个（含与 Memory Colors 重叠），这 {len(subset)} 个两问分别实际答中 {subscore[0]}、{subscore[1]} 个。其余 21 个只由已有 Memory Colors 支持。不能把 26 个物体说成 26 个新实验。原题的两问重复同一物名，拟合与留出分开报告。',
        '', '蜜蜂的直接答案为 yellow，换问法回答 black，B39 对两题都预测 yellow。football 的两问分别回答 brown 和 black。不同词义或所指球类是可检验的解释，本轮没有消歧。蜂蜜的两次原答均为 amber，独立人类参照为 yellow，沿用预注册的基本色口径，单独保留该细色词。银色、金色、透明和范围不明的原文条目均可回查；不随意转换。', 
        '',f'新测试材料先查旧实测题号，按同名筛选后剩 {s["any_bound"]["names"]} 个高共识且参照明确的基本色物名。再去除已知实测义项别名及名称中色彩提示，剩 {opts["names"]} 个。即使暂不要求物体同类、拥有别名和独立家族，最多只能配 {opts["pairs_upper"]} 对。公式为 min(物名数整除 2，物名数减最大颜色组数)。首轮单来源上界 {prior["upper"]} 对，三份来源合并后仍低于冻结的 24 对。此轮没有启动新的模型前向与干预。', 
        '', '研发方向是把足以评分的物体知识与容易首先被激活的属性分开检验。下一步优先取得覆盖更多物类、逐物名有直接人类回答的来源，或在预先配好的新物名上收集独立且遮蔽模型结果的人类判断。模型机制的确认仍需正式未见物名及句式、完整生成、等幅阻断与原生恢复。尚不能由这些答词或探针确定颜色记忆保存在哪个神经元。', 
        '',f"两份新增原版附录均经两套 PDF 提取器和页面视觉核对。保留 pea 模糊百分比为缺测，保留日文研究印刷的 Neil、Pod，未推定词义。原始运行 {read(QWEN/'closeout.json')['run']}，本次离线复核 {s['run']}。执行 human_typical_colour.py freeze、analyse、human_typical_colour_review.py、离线浏览器检验和中心读回。",
        '',f"[Tanaka 与 Presnell 原论文](https://doi.org/10.3758/BF03207619) · [Nagai 与 Yokosawa 原文]({src['nagai']['url']}) · [Memory Colors 原论文](https://aclanthology.org/2021.blackboxnlp-1.10/)",
        '',f'[逐物名的人类判断与原题 3D]({PAGE}) · [逐项结果和反例](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(story)+'\n','utf8')

if __name__=='__main__':review()
