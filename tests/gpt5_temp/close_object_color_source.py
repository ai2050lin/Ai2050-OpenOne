"""Review the completed experiment against raw BF16 and check formal archive bytes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha


def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]


def close(work,token):
    out=checked_dir(ROOT/'tests/gpt5/result/object_color_source_transfer_v1',48*2**20,operation='核实归档与颜色回放')
    server=Client(token_file=token);summary=read(work/'conclusion.json');rows=lines(work/'case_results.jsonl')
    qa=read(out/'browser-check.json');targets=lines(work/'questions.jsonl')
    assert qa['locked'] and not qa['errors'] and qa['cases']==len(targets)==len(rows)
    row=next(r for r in rows if r['case_id']==qa['sample'])
    with np.load(work/(row['cohort']+'-B39.npz'),allow_pickle=False) as f:
        idx=list(f['ids']).index(row['case_id'])
        for field in 'gua':
            value=(np.uint32(f[field][idx,16269])<<np.uint32(16)).view(np.float32)
            assert value==qa['points'][field]['point']['z']
    checked=[r for r in rows if 'correct' in r];lookup={q['case_id']:q for q in targets}
    assert len(checked)==summary['measured'] and sum(r['correct'] for r in checked)==summary['exact']
    def zh(r):return '发现' if r['cohort']=='discovery' else '留出'
    prefix=['# 同一物体的常识色与档案赋色','',
        '本地 Qwen3-14B，原生 BF16。复制品的涂色卡可以与实物常见颜色一致或相反。只换问题中的来源或整句卡片的位置，比较完整自由答案。空卡的整篇提示没有基本颜色词。使用两种问法，每个物体有 20 道题。','',
        f"冻结 {len(targets)} 题，实际自由生成 {len(checked)} 题，覆盖 {len(set(r['noun'] for r in checked))} 个名称。{summary['eos']} 题在 12 个新 token 的预算内自然结束；{summary['exact']} 题严格答对。原生干预 {summary['edited']} 题。",'',
        '| 面板及真实参照色 | 空卡问实物 | 同色卡问实物 | 同色卡问复制品 | 异色卡问实物 | 异色卡问复制品 |',
        '|---|---:|---:|---:|---:|---:|']
    for stage in ['discovery','held']:
        pool=[r for r in checked if r['cohort']==stage]
        if not pool:continue
        for col in ('green','gray'):
            counts=[]
            for source,card in [('usual','empty'),('usual','same'),('card','same'),('usual','opposite'),('card','opposite')]:
                rr=[r for r in pool if (r['color'],r['source'],r['card'])==(col,source,card)]
                counts.append(f"{sum(r['correct'] for r in rr)}/{len(rr)}")
            prefix.append('| '+' | '.join([zh(pool[0])+' '+col,*counts])+' |')
    prefix+=['','冻结门对每个颜色、问法和位置分别判断。每格至少 8 个物体，其中 75% 须答对；冲突卡下，同一物体的两个来源也须同时答对。']
    for stage,g in summary['gates'].items():
        failed=[(k,c) for k,c in g['cells'].items() if not c['passed']]
        prefix+=['',f"{stage} 的 48 个检查中达到阈值 {48-len(failed)} 项。"]
        if failed:
            if all(c['correct']==0 and c['n']==8 for k,c in failed):prefix.append('这些格子均为 0/8。逐格计数保存在 conclusion.json。')
            else:prefix.append('未过门的格子（严格命中／名称数）为 '+ '，'.join(f"{k} {c['correct']}/{c['n']}" for k,c in failed)+'。')
    if summary['stopped_at']=='discovery':
        prefix+=['','发现面板未过联合门，400 道新照片物类题保持封存。没有进行单元抑制或恢复。']
    elif summary['stopped_at']=='held':
        prefix+=['','新照片物类未过联合门，保留原题和原场，没有进行单元抑制或恢复。']
    else:
        causal=summary['causal'];prefix+=['',f"干预中有 {sum(c['passed'] for c in causal['cells'].values())}/16 个比较通过剂量、精确恢复、样本量和效应阈值。"]
    wrong=sorted((r for r in checked if not r['correct']),key=lambda r:(r['card']!='opposite',r['source']!='usual',r['case_id']))
    examples=[];seen=set()
    for r in wrong:
        if r['noun'] in seen:continue
        seen.add(r['noun']);q=lookup[r['case_id']]
        examples.append(f"- {r['part']}（{r['case_id']}），档案写 {q['paint'] or '空'}，问{'实物' if r['source']=='usual' else '复制品'}。参照 {r['expected']}，实际 {json.dumps(r['output'],ensure_ascii=False)}，{'自然结束' if r['eos'] else '达到生成上限'}。")
        if len(examples)==6:break
    if examples:prefix+=['','## 原题反例','',*examples]
    prefix+=['','## 已知局限与原值','',
        '这里的“实物色”是人类给名称的典型色或公开照片中的众数。真实物体可能多色，同一物体的不同部位也可能不同。银色等自由回答会保留原词，按冻结的 gray/grey 口径计为未命中。每个物体的重复问法、卡片位置和来源都有相同家族标识。新面板按名称隔离，不能排除上位物类、同义表达或预训练接触。','',
        'B39 末位置原生字段为 G、U、A、注意力后残差和块末残差。Aᵢ = SiLU(Gᵢ) × Uᵢ，单元在该处写入 AᵢWdown[:,i]。三维回放允许查看冻结绿色组的 32 个单元和单元 16269；归档 NPZ 保留 17,408 个单元，不只保留在界面选出的 33 个。本轮没有从数值高低推定知识存储、反射光谱或固定的上游注意力头。','',
        '原回答包括 Green.、Gray.、Silver. 等，句末英文句点会使严格格式失败。进一步区分色义命中与标点失败需要单独保留口径，原门与未开封材料继续有效。3D 初版因依赖许可文字嵌套在脚本注释中未能载入；经浏览器和原始 NPZ 逐项复核的版本是 object-source-3d-reviewed.html。','',
        '运行 ID '+summary['run_id']+'。逐题答案、完整输入和冻结协议可在正式测试档案按运行 ID 检索，技术回执与独立科学审查分别记录。']
    prefix+=['','## 与真实物体颜色总图谱的关系','',
        '前一阶段在 957,685 个带基本色的照片实例中，760,742 个可归入 4,312 个唯一词义。Qwen 实际接受过的不同英文名称为 1,421。本轮发现物体来自这份旧材料，仅新照片面板真正执行后才增加已测名称数。'+
        f"本轮新增实际测量的照片名称为 {len({r['noun'] for r in checked if r['cohort']=='held'})} 个。照片实例、概念名称、经过干预的物类要各自计数。",'',
        '先前在 27 个绿色参照物类和 12 个灰色参照物类，抑制事先冻结的对应 B39 单元组，在两种命名问法上都比等幅对照更能削弱该颜色词的优势。两组各有 32 个单元，其中 12 个重合。B29/H14 作为常识命名的候选头、B26/H36 作为档案研究的旧头，均未被证明为这些物类通向 B39 的共同上游。该证据支持末层对词的条件性写入；要解释几十万种实物的颜色关系，还缺少可靠的概念与部位标注、跨大类上游证据及对新对象的预测。客观光谱与照片成像还需要相应传感证据。','',
        '在已登记的正式中心前序运行 routine-run-7tfvu44i-1795708025384067000 中可复核原生组、等幅对照和恢复。']
    name='物体常识色与档案色-结果.md';(out/name).write_text('\n'.join(prefix)+'\n',encoding='utf-8')
    local=read(work/'server-receipt.json');rid=local['run_id'];assert rid==summary['run_id']
    matched=server.request('/runs?'+urlencode(dict(method='b39-object-color-naming-context.v1',limit=50)))
    record=next(r for r in matched['items'] if r['id']==rid)
    assert record['source_run_id']=='routine-run-7tfvu44i-1795708025384067000' and '常识' in record['reason']
    pub={'source-color-review.md':out/name,'source-color-browser.json':out/'browser-check.json',
         'source-color-browser.cjs':ROOT/'tests/gpt5/test_object_color_source_view.cjs','object-source-3d-reviewed.html':out/'object-source-3d-reviewed.html',
         'source-color-view-reviewed.py':ROOT/'tests/gpt5/object_color_source_view.py'}
    manifest=read(work/'archive-files.json')
    if any(n not in {a['name'] for a in local['artifacts']} for n in pub):
        save(work/'pre-review-receipt.json',local)
        for n,path in pub.items():
            shutil.copyfile(path,work/n);manifest['files'].append(dict(path=n,role='script' if n.endswith(('.cjs','.py')) else 'derived',retention='important'))
        save(work/'review-archive-files.json',manifest)
        local=server.submit(rid,work/'review-archive-files.json','completed',json.dumps(summary,ensure_ascii=False),parent_manifest_sha=local['manifest_sha256'])
    receipt=server.request('/runs/'+rid+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==local['receipt_sha256']
    byname={a['name']:a for a in receipt['artifacts']}
    files=['questions.jsonl','case_results.jsonl','conclusion.json','object-source-3d.html',*[p.name for p in work.glob('*-B39.npz')],*pub]
    for n in files:
        a=byname[n]
        with server.http.open(Request(server.base+'/api/test-archive/objects/'+a['sha256'],headers=server.auth),timeout=120) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(work/n)
    save(out/'closeout.json',dict(run_id=rid,receipt=local['receipt_sha256'],evidence=receipt['evidence_status'],verified_files=files,
        native_browser_match=qa['sample'],artifacts=len(byname),measured=len(checked),generated=sum(r['eos'] for r in checked),
        source_run_id=record['source_run_id'],new_validation=record['reason'],missing=len(rows)-len(checked)))
    print(rid,local['receipt_sha256'],len(byname),flush=True)

if __name__=='__main__':close(Path(sys.argv[1]),Path(sys.argv[2]))
