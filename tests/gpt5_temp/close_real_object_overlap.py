"""Validate the full 3D payload and read back the official overlap experiment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.request import Request
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(b) for b in p.read_bytes().splitlines()]
def close(w,key):
    out=checked_dir(ROOT/'tests/gpt5/result/real_object_color_shared_units_v1',32*2**20,operation='绿灰部分组回放与中心逐件回读')
    rep=read(w/'conclusion.json');p=read(w/'protocol.json');rows=lines(w/'case_results.jsonl');qs={q['case_id']:q for q in lines(w/'questions.jsonl')};qa=read(out/'browser-check.json')
    doc3=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',(w/'overlap-3d.html').read_text(encoding='utf8'),re.S)[1])
    vv={v['id']:v for v in doc3['rows']};units=doc3['units'];assert len(units)==len(set(units))==52 and len(qs)==len(vv)==len(rows)==qa['cases'] and qa['locked'] and not qa['errors']
    count=0
    for path in w.glob('*-native.npz'):
        with np.load(path) as z:
            for k in ('g','u','a'):
                if k not in z:
                    assert all(k not in vv[str(i)]['values'] for i in z['ids']);continue
                raw=(z[k][:,units].astype(np.uint32)<<16).view(np.float32)
                got=np.asarray([vv[str(i)]['values'][k] for i in z['ids']],dtype=np.float32)
                assert np.array_equal(got,raw);count+=raw.size
    for t in qa['tests']:
        for f,v in t.items():
            if f!='id':assert v['raw']==vv[t['id']]['values'][f][units.index(5556)]
    for r in rows:
        v=vv[r['case_id']];q=qs[r['case_id']]
        assert v['answer']==r['output']==r['arms']['native']['top_text'] and v['token']==q['input_ids'][-1] and v['position']==len(q['input_ids'])-1 and v['prompt']==q['prompt']==r['input']
        assert v['reason']==r['missing']
        for name,arm in r['arms'].items():assert v['arms'][name]==[arm[k] for k in ('T','D','TV','top_text')]
    assert rep['edited']==rep['restored']==78
    names={'shared':'共享 12','gray_only':'灰色独有 20','green_only':'绿色独有 20','rotate':'旋转','control':'等数匹配','opposite':'另一色独有组'}
    report=['# 绿灰两组 B39 单元的共同部分和差异部分','',
        '前一轮发现绿色、灰色各 32 个末层单元能改变一部分物体的颜色首词。本次固定原来的坐标，把交集 12 个、绿色独有 20 个、灰色独有 20 个分别阻断，同时测原来两个 32 单元组合。研究问题是共享组是否普遍增加这两色物体说出颜色词的倾向，各自独有的单元是否推动相应颜色战胜另一颜色。','',
        '用 39 个原有照片物类的两个原题校准，直接复用原生末位置 A、注意力后残差和末残差，核对原有的首 token 与 11 色分数。本段物类和问法以前已公开。另以《Handbook of Mineralogy》的手标本颜色、RRUFF 分类名录确定全新命名矿种的适用参照。筛查 493 个候选名，按宏观体色、资料可判读、名称匹配和旧材料排除筛得 53 个。矿物颜色条件只包括本版可核实的基本色，微观或抛光截面颜色另计。','',
        '| 材料 | 两种问法分别给出目标首词 | 有记录的族数 | 干预 |','|---|---:|---:|---|']
    for panel,g in rep['gates'].items():
        report.append(f"| {panel} | "+'，'.join(f"{v['hits']}/{v['n']}" for v in g['cells'])+f" | {g['known_families']} | "+('进行' if g['passed'] else '首词门未过')+' |')
    report+=['','照片中“族”按原物类词义计，可能有近义词；新领域按矿物结构组计。第二种矿物问法末尾是 *the geologist writes*，53 题中 52 个首词为 down。第一种问法有 30/53 首词是 a。实验只测一个生成 token，这些回答之后会说什么尚未测量。矿物结果不构成对颜色知识或这些单元作用的否定。','',
        '对每题计算 T（所有登记基本色词 token 的合计概率对词表其余项的 log 胜算）和 D（参照色对另一色的对数几率）。抑制后相对于对照下降，差值记为正。对照中记录原始写入量比、最终实际剂量、同数量候选、恢复及全词表总变差，逐题结果也含原始两组与分组的联合作用差。物体级重采样 99% 区间；两种问法均须有至少 12 个且 80% 以上的剂量合格物体。','',
        '| 颜色／问法 | 单元组 | 对照 | 合格物类 | 平均差（logit） | 99% 区间 | 过门 |','|---|---|---|---:|---:|---|---|']
    for k,v in rep['contrasts'].items():
        st,col,f,target,control=k.split('/');mean='无' if v['mean'] is None else f"{v['mean']:.3f}";ci='无' if not v['ci99'] else ' ～ '.join(f'{a:.3f}' for a in v['ci99'])
        report.append(f"| {col} / {int(f)+1} | {names[target]} | {names[control]} | {v['valid']}/{v['n']} | {mean} | {ci} | "+('是' if v['passed'] else '否')+' |')
    report+=['','共享组同旋转对照相比，在两种颜色的两种旧问法中均降低色词整体胜算；使用等数量、逐单元匹配原生写入能量的对照时，第二问法的可用样本不足。灰色独有组与等数对照的分差在两问法中稳定。绿灰两个独有组完整沉默的天然剂量不同，四个面板没有一个物体符合两组原始幅度在 0.5–2 倍之内的要求。即使强行放大后剂量相等，原门继续判为缺测。旧物类上还不能认定两个组的职责已分开，更不能据此推到新矿种。','']
    for r in (next(r for r in rows if r['stage']=='historical' and r['arms']['shared']['top']!=r['top']),
              next(r for r in rows if r['stage']=='mineral' and r['frame']==1 and r['output'].strip()=='down')):
        report.append(f"- {r['case_id']} 原生首词为 {r['output']!r}。"+(f"阻断共享组后为 {r['arms']['shared']['top_text']!r}，旋转对照为 {r['arms']['shared/rotate']['top_text']!r}。" if r['restored'] else f"资料参照为 {r['expected']}；该面板保留未干预原因。[来源]({r['source_url']})"))
    report+=['',f"三维回放共 {len(rows)} 道题。52 个共享或独有单元的 {count:,} 个可见原值逐个对照了原场，每题的输入末位置、token、首词及所有操作下的显示分数都与逐题记录相符。旧档案里缺少的 G 和 U 在回放中提示；本轮新矿物题保存全部 17,408 单元的 G/U/A。78 道执行干预的历史题原生恢复全部通过。科学状态待独立审核。",'',
        '下一项固定两组都能达到的较小剂量，使用介于天然激活和零之间的部分抑制，同题同范数比较；另用独立材料和能完整生成色词的输出格式检验跨类推广。']
    outmd=out/'绿灰共享与各自单元-结果.md';outmd.write_text('\n'.join(report)+'\n',encoding='utf8')
    c=Client(token_file=key);rid=rep['run_id'];proof=read(w/'server-receipt.json')
    extra={'overlap-report.md':outmd,'overlap-browser-check.json':out/'browser-check.json','overlap-qa.cjs':ROOT/'tests/gpt5/test_real_object_overlap_view.cjs'}
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    if not set(extra)<={a['name'] for a in ack['artifacts']}:
        manifest=read(w/'archive-files.json')
        for n,f in extra.items():
            shutil.copyfile(f,w/n);manifest['files'].append(dict(path=n,role='script' if n.endswith('.cjs') else 'derived',retention='important'))
        save(w/'overlap-files.json',manifest);ack=c.submit(rid,w/'overlap-files.json','completed',json.dumps(rep,ensure_ascii=False),parent_manifest_sha=proof['manifest_sha256'])
    verify=c.request('/runs/'+rid+'/receipt?verify=true');assert verify['readback_verified'] and verify['receipt_sha256']==ack['receipt_sha256']
    for a in verify['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=160) as response:
            assert hashlib.file_digest(response,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(out/'closeout.json',dict(run=rid,receipt=verify['receipt_sha256'],evidence=verify['evidence_status'],artifacts=len(verify['artifacts']),values=count,work=str(w.resolve())))
    print(rid,len(verify['artifacts']),count)
if __name__=='__main__':close(Path(sys.argv[1]),Path(sys.argv[2]))
