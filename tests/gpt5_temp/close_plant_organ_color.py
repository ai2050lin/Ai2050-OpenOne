"""Read back the new real-plant benchmark, its per-organ references and native replay."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
from zipfile import ZipFile

from close_object_color_form import ROOT,read,lines,verify_replay
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

def close(w,key):
    out=checked_dir(ROOT/'tests/gpt5/result/plant_part_color_material_v1',32*2**20,operation='核对同物种花色果色出处与3D')
    server=Client(token_file=key);report,qa,plan,rows,index,values=verify_replay(w,out)
    inv=read(out/'source-inventory.json');questions=lines(w/'questions.jsonl');obs={r['row_id']:r for r in lines(out/'organ-observations.jsonl')}
    with ZipFile(w/'plant-reference.zip') as z:
        assert z.testzip() is None
        for n,v in inv['sources'].items():
            assert hashlib.sha256(z.read('data/'+n+'/data.csv')).hexdigest()==v['data_sha']
            assert hashlib.sha256(z.read('data/'+n+'/metadata.yml')).hexdigest()==v['metadata_sha']
    for q in questions:
        refs=[obs[k] for k in q['source_row_ids']]
        assert refs and all((v['taxon'],v['organ'],v['label'],v['skip'])==(q['noun'],q['part'],q['expected'],None) for v in refs)
    receipt=read(w/'server-receipt.json');rid=report['run_id']
    r=next(v for v in server.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'],limit=40)))['items'] if v['id']==rid)
    assert r['reason'] and r['source_run_id']=='routine-run-0iu68ny8-1795710657983664100'
    doc=['# 同一植物的花与果实，Qwen 能分别说对颜色吗？','',
        '固定双名法学名、说话方式和输入位置，只替换 flower 或 fruit。题干没有给出植物的颜色，两项均须在不受约束的完整生成中给出符合参照的单个小写词并自然结束。','',
        f"从六份带出处的开放植物学资料提取 {inv['raw_rows']:,} 条花／果色记录；按本方案接受了 {inv['binomials']:,} 个至少有一种器官记录的学名。{inv['both_organs']:,} 个学名有两种器官的记录。严格保留各方都只记载同一个基本色的部位，有 {inv['unambiguous_pairs']} 个物种的两个部位均合格，其中 {inv['different_pairs']} 个物种的花、果异色，分属 {inv['eligible_genera']} 个属。从每属预先选一个物种，交替分入发现与留出。多色与互相矛盾的描述保存在原表。",'',
        '| 问法 | 花色正确 | 果色正确 | 同一物种两项都正确 | 不看学名、仅按器官众数，两项都正确 |','|---|---:|---:|---:|---:|']
    for stage,g in report['gates'].items():
        for frame in ['0','1']:
            f=g['cells'][frame+'/flower'];t=g['cells'][frame+'/fruit'];pair=g['pairs'][frame]
            doc.append(f"| {stage} {int(frame)+1} | {f['hits']}/{f['n']} | {t['hits']}/{t['n']} | {pair['both']}/{pair['n']} | {g['baselines'][frame]['organ-both']}/{pair['n']} |")
    doc+=['',f"实际跑 {report['measured']} 题，{report['eos']} 题自然结束，严格通过 {report['strict']} 题。发现阶段的器官众数基线逐属排除正在预测的物种。问法切换仍是相同物种，不累加为独立样本。"]
    if report['stopped_at']=='discovery':doc+=['','发现未达到两种问法中花、果分别至少 75% 且同物种两种同时至少 60% 的冻结门。剩余发现之外的属未做任何模型前向。']
    same=defaultdict(dict)
    for rr in rows:
        if 'correct' in rr and rr['frame']==0:same[rr['noun']][rr['part']]=rr
    outcomes={}
    for n,z in same.items():
        hit=sum(v['correct'] for v in z.values())
        if hit not in outcomes:outcomes[hit]=(n,z)
    doc+=['','## 可回到原题的例子','']
    for hit in sorted(outcomes):
        n,z=outcomes[hit];doc.append(f"- *{n}*。花色记录 {z['flower']['expected']}、模型回答 {z['flower']['output']}；果色记录 {z['fruit']['expected']}、模型回答 {z['fruit']['output']}。")
    doc+=['','## 可以解释到哪里','',
        '部分学名的器官判断正确，整体仍可能依赖常见花色、果色或拉丁词根。两种器官都答对的表现须高于只看器官的基线，才值得进一步追踪对象到输出的电路。这轮只测了自然前向；B39 单元的观测不能确认某个物种或某种颜色存在专属神经元。学名罕见、没有提供俗名、物种所处地区及生长期、不同资料共享底本、以单色筛除大量多色描述，均限制外推。','',
        '本轮只统计带明确器官的学名。该数据的学名不可直接与以前的英文通用名数量相加。下一阶段可在有出处的同一物种上对照俗名和学名，同时冻结器官先验、无颜色词俗名以及新的留出属，区分认不出名字和认得物种却不会按部位取色。','',
        f"正式运行 {rid}。逐题对照完整输入、生成 token、物种器官原表行，以及 3D 所显示的 {values:,} 个末位置 B39 数值；所有自然原场保留。",'',
        '## 来源及许可','',
        'AusTraits（Falster、Gallagher、Wenk 等），原始贡献者保留版权，所选数据按 CC BY 4.0 复用。特别致谢 National Herbarium of NSW 和 PLantNET。引用的固定版本包括 NSW 的 PLantNET 2014、2023、2024 表，Royal Botanic Gardens Victoria 的 VicFlora，DCEEW 的 SPRAT，以及 Lily Dun、Hervé Sauquet 的 eFLOWER 资料。原表及各自的 metadata.yml 随运行归档。[AusTraits 论文](https://doi.org/10.1038/s41597-021-01006-6) · [固定版本和许可](https://github.com/traitecoevo/austraits.build/tree/'+inv['commit']+')']
    (out/'真实植物花色与果色-研究总结.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
    pub={'organ-color-summary.md':out/'真实植物花色与果色-研究总结.md','organ-browser-proof.json':out/'browser-check.json','organ-browser-test.cjs':ROOT/'tests/gpt5/test_object_color_source_view.cjs',
         'eflower-sources.yml':out/'upstream/data/eFLOWER_Dun_2022/sources.yml'}
    manifest=read(w/'archive-files.json')
    if not set(pub)<={a['name'] for a in receipt['artifacts']}:
        save(w/'pre-review-receipt.json',receipt)
        for n,src in pub.items():
            shutil.copyfile(src,w/n);manifest['files'].append(dict(path=n,role='script' if n.endswith('.cjs') else 'derived',retention='important'))
        save(w/'review-archive-files.json',manifest);receipt=server.submit(rid,w/'review-archive-files.json','completed',json.dumps(report,ensure_ascii=False),parent_manifest_sha=receipt['manifest_sha256'])
    ack=server.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and receipt['receipt_sha256']==ack['receipt_sha256']
    for a in ack['artifacts']:
        with server.http.open(Request(server.base+'/api/test-archive/objects/'+a['sha256'],headers=server.auth),timeout=150) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(out/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],source=r['source_run_id'],evidence=ack['evidence_status'],artifacts=len(ack['artifacts']),
        checked_values=values,verified_questions=len(questions),measured=report['measured'],new_validation=r['reason']))
    print(rid,ack['receipt_sha256'],values,flush=True)

if __name__=='__main__':close(Path(sys.argv[1]),Path(sys.argv[2]))
