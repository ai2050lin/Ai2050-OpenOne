"""Check every question against the taxon, two independent name sources and both organ lists."""
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
from zipfile import ZipFile
from close_object_color_form import ROOT,read,lines,verify_replay
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from plant_alias_organ import MAPPING,norm
from shared.dist_protocol.test_archive import file_sha,digest
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save

def finish(w,key):
    out=checked_dir(ROOT/'tests/gpt5/result/plant_alias_organ_v1',80*2**20,operation='物种同指、器官原值及正式归档核验')
    server=Client(token_file=key);rep,qa,plan,rows,idx,values=verify_replay(w,out)
    qs={q['case_id']:q for q in lines(w/'questions.jsonl')};panel={r['taxon']:r for r in lines(out/'panel.jsonl')};gates=rep['gates']
    rule=read(out/'name-cue-audit-plan.json');assert rule['parent_plan']==digest(plan)
    def cue(name):return any(term in norm(name).split() for term in rule['target_word_patterns'])
    with ZipFile(w/'reference-facts.zip') as z:
        assert z.testzip() is None
        for name,row in panel.items():
            for a in [row,row['foil']]:
                n=a['taxon'];b=z.read('source/'+n.lower().replace(' ','-')+'.json');s=json.loads(b)
                assert s['page_name']==s['gbif_match']['canonicalName']==n and s['gbif_match']['usageKey']==a['gbif']
                assert a['alias'] in s['aliases'] and norm(a['alias']) in {norm(y['name']) for y in s['english']}
                assert s['gbif_match']['family']==row['family']
            assert not set(row['colors']['flower'])&set(row['colors']['fruit'])
    for rr in rows:
        q=qs[rr['case_id']];n=panel[q['noun']]
        if q['task']=='colour':
            assert set(q['answers'])=={MAPPING[k] for k in n['raw'][q['part']]}
        else:
            label='alias' if q['mode']=='latin-to-common' else 'taxon'
            assert q['options']['ab'.index(q['answers'][0])]==n[label] and set(q['options'])=={n[label],n['foil'][label]}
    inv=read(out/'source-inventory.json');proof=read(w/'server-receipt.json');rid=rep['run_id']
    record=next(r for r in server.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'],limit=40)))['items'] if r['id']==rid)
    assert record['reason'] and record['source_run_id']=='routine-run-2pbqgnii-1795711291810659700'
    doc=['# 认得植物名字之后，Qwen 能分别说对花色和果色吗？','',
        '在本地 Qwen3-14B 上，同一物种有两项独立测试。辨名时，从两个同科名称中选出该物种，交换选项顺序，再反向匹配；四题全对才列为“辨认成功”。选色时，每题只出现俗名或学名中的一个，不给对应的另一名字，也不给备选颜色。同一植物分别问花和果实，两者的资料颜色集合互不相交。','',
        f"从 {inv['attempted']} 个预先列出的园艺与日常植物学名开始，大学资料页与 GBIF 接受种标识及英文俗名交叉核对，筛得每属一个物种，共 {len(panel)} 属。此前试验用过的属被排除。发现与留出各 {len(panel)//2} 属，作为干扰项出现的属也不跨面板。这里没有独立的物种熟悉度调查。资料列出多种可能的颜色时，命中其中任何一种均可，不能据此推断最典型的色词。",'',
        f"冻结 {len(qs)} 题，实测 {rep['measured']} 题，{rep['eos']} 题在 12 个新 token 内自然结束。每题保存原始答案。中心运行 {rid}，科学状态待审。"]
    audit={}
    for stage,g in gates.items():
        stage_cn='发现' if stage=='discovery' else '留出';sd={r['case_id']:r for r in rows if r['cohort']==stage and 'correct' in r}
        con=g['identity_controls'];doc+=['',f'## {stage_cn}面板','',
            f"双向辨名四题均正确 {g['identity_all4']}/{g['n']} 个属；只用拼写相似度为 {g['lex_identity'].get('string_similarity_all4',0)}/{g['n']}。同属近邻干扰下为 {con.get('same_genus-all4',0)}/{con.get('same_genus-n',0)}，同科异属干扰下为 {con.get('same_family_other_genus-all4',0)}/{con.get('same_family_other_genus-n',0)}。",'',
            '| 提供的名字与问法 | 花命中 | 果实命中 | 两种器官都命中 | 器官先验双中 | 字形近邻双中 | 已认出名字却至少错一项 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for typ in ('common','latin'):
            for f in (0,1):
                k=f'{typ}/{f}';v=g['pairs'][k];n=v['n'];nf=v['recognized'];cell=lambda organ:g['cells'][k+'/'+organ]['hits']
                doc.append(f"| {('俗名' if typ=='common' else '学名')}{f+1} | {cell('flower')}/{n} | {cell('fruit')}/{n} | {v['both']}/{n} | {v['organ_baseline']}/{n} | {v['name_baseline']}/{n} | {v['recognized_fail']}/{nf} |")
        fam=set(g['recognized']);flagged={n for n in fam if cue(n+' '+panel[n]['alias'])}
        stable=set(g['shared_recognized_failures']);rest=fam-flagged
        audit[stage]=dict(recognized=len(fam),flagged=sorted(flagged),shared_failure=sorted(stable),remaining=len(rest),shared_remaining=sorted(stable&rest))
        doc+=['',f"在两种名字、两种问法中每次都至少错一个器官的已识别物种为 {len(stable)}/{len(fam)}。标记可能暗示颜色的词（如 Olive、Sour Cherry、sanguinea）后，去除标记项仍有 {len(stable&rest)}/{len(rest)}。该附加口径在主协议登记后、读取模型结果前单列，只作敏感性检查。"]
        candidates=sorted(stable)[:2] or sorted(fam)[:1]
        for n in candidates:
            t=panel[n];vv=[r for r in sd.values() if r['noun']==n and r['task']=='colour' and r['mode']=='common' and r['frame']==0]
            byp={r['part']:r for r in vv}
            doc+=['',f"例如 *{n}*（{t['alias']}）通过全部辨名题。在俗名问法一，花色参考 {' / '.join(t['colors']['flower'])}，实际 {byp['flower']['output']}；果色参考 {' / '.join(t['colors']['fruit'])}，实际 {byp['fruit']['output']}。[大学原始资料]({t['url']}) · [GBIF 物种身份](https://www.gbif.org/species/{t['gbif']})"]
    doc+=['','## 结论边界','']
    if 'held' not in gates:doc.append('发现面板辨名或格式未达预注册标准，整属留出保持未运行。归档保留未开封题及原因。')
    else:
        g=gates['held']
        doc.append(('独立留出达到预注册的“部分已认出物种仍选错器官色”条件。' if g['residual_fail_criterion'] else '留出未达到预注册的“部分已认出物种仍选错器官色”条件。')+
            '具有辨名能力的物种仍可能存在更细的物种识别、品种、生长阶段或部位歧义。同科二选一仅操作性地测量名称匹配。')
    doc+=['',('正式两阶段的颜色机制行为条件通过，后续因果实验仍需原生对照。' if rep['causal_eligible'] else
        '预注册的颜色机制条件未全部满足。此轮的 B39 初始场只记录观察，不用事后筛出的物种确认电路。'),
        '两种问法与两个名字属于同一物种的重复测量。俗名唯一性只在收集的候选范围内查证。部分名称本身有颜色或材料联想，眼前的比对不能排除所有线索。花与果的参考集合、同科干扰项列表、GBIF 接受种键、真实回答与每个源字段都可回查。','',
        f"3D 回放核对 {values:,} 个可见的 B39 原始 G/U/A 数、所有已测题的原始生成 token 和输入末位置。另存所有 17,408 个原生单元的末位置值。",'',
        '资料来自 [NC State Extension Gardener Plant Toolbox](https://plants.ces.ncsu.edu/) 和 [GBIF](https://www.gbif.org/)。归档保存供复核的事实字段、来源页、标识、获取时间与哈希。']
    (out/'俗名学名与花果颜色-研究总结.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
    save(out/'name-cue-audit.json',audit);pub={'plant-alias-summary.md':out/'俗名学名与花果颜色-研究总结.md','alias-browser-check.json':out/'browser-check.json',
        'alias-replay-test.cjs':ROOT/'tests/gpt5/test_object_color_source_view.cjs','name-cue-audit-plan.json':out/'name-cue-audit-plan.json','name-cue-audit.json':out/'name-cue-audit.json'}
    manifest=read(w/'archive-files.json')
    if not set(pub)<={a['name'] for a in proof['artifacts']}:
        save(w/'before-summary-receipt.json',proof)
        for n,path in pub.items():
            shutil.copyfile(path,w/n);manifest['files'].append(dict(path=n,role='script' if n.endswith('.cjs') else 'derived',retention='important'))
        save(w/'summary-files.json',manifest);proof=server.submit(rid,w/'summary-files.json','completed',json.dumps(rep,ensure_ascii=False),parent_manifest_sha=proof['manifest_sha256'])
    ack=server.request('/runs/'+rid+'/receipt?verify=true');assert ack['receipt_sha256']==proof['receipt_sha256'] and ack['readback_verified']
    for a in ack['artifacts']:
        with server.http.open(Request(server.base+'/api/test-archive/objects/'+a['sha256'],headers=server.auth),timeout=170) as fh:
            assert hashlib.file_digest(fh,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(out/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],source=record['source_run_id'],added=record['reason'],evidence=ack['evidence_status'],
        artifacts=len(ack['artifacts']),values=values,questions=len(qs),measured=rep['measured'],work=str(w.resolve())))
    print(rid,ack['receipt_sha256'],len(ack['artifacts']),values,flush=True)

if __name__=='__main__':finish(Path(sys.argv[1]),Path(sys.argv[2]))
