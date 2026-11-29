"""Check every displayed number and response, publish the form assay summary and browser proof."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(line) for line in p.read_bytes().splitlines()]
def verify_replay(w,out):
    report=read(w/'conclusion.json');qa=read(out/'browser-check.json');p=read(w/'protocol.json')
    rows=lines(w/'case_results.jsonl');qs={q['case_id']:q for q in lines(w/'questions.jsonl')};byid={r['case_id']:r for r in rows}
    replay=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',(w/'object-source-3d.html').read_text(encoding='utf-8'),re.S)[1])
    units=replay['units'];allviews={v['id']:v for v in replay['rows']};assert len(units)==len(set(units))==33
    assert qa['locked'] and not qa['errors'] and qa['cases']==len(qs)==len(rows)==len(allviews)
    tokenizer_file=ROOT/'models/hf/Qwen3-14B/tokenizer.json';assert file_sha(tokenizer_file)==p['acquisition']['tokenizer_sha256']
    tok=Tokenizer.from_file(str(tokenizer_file));eos={151643,151645};values=0
    for r in rows:
        q=qs[r['case_id']];v=allviews[r['case_id']]
        assert q['prompt']==r['input']==v['input'] and r['expected']==q['expected']==v['expected']
        assert v['p']==len(q['input_ids'])-1 and v['token']==q['input_ids'][-1]
        if 'generated_ids' not in r:
            assert v['field'] is None and v['missing']==r['missing']
            continue
        ids=r['generated_ids'];ended=ids[-1] in eos
        assert ended==r['eos'] and ids==v['ids'] and tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)==r['output']==v['text']
        expected=set(q.get('answers',[q['expected']]))
        if 'gray' in expected:expected.add('grey')
        assert (ended and r['output'] in expected)==r['correct']
    for path in sorted(w.glob('*-B39.npz')):
        with np.load(path,allow_pickle=False) as fields:
            for k in ('g','u','a'):
                raw=(fields[k][:,units].astype(np.uint32)<<16).view(np.float32)
                shown=np.asarray([allviews[str(i)]['field'][k] for i in fields['ids']],np.float32)
                assert np.array_equal(raw,shown);values+=raw.size
                assert qa['points'][k]['point']['z']==allviews[qa['sample']]['field'][k][units.index(16269)]
    assert values==report['measured']*33*3
    return report,qa,p,rows,byid,values

def close(w,key):
    out=checked_dir(ROOT/'tests/gpt5/result/object_color_form_transfer_v2',32*2**20,operation='核验所有表单值与回放')
    server=Client(token_file=key);report,qa,p,rows,byid,values=verify_replay(w,out)
    proof=read(w/'server-receipt.json');rid=report['run_id']
    record=next(r for r in server.request('/runs?'+urlencode(dict(method=p['analysis']['method_version'],limit=30)))['items'] if r['id']==rid)
    assert record['reason'] and record['source_run_id']=='routine-run-yl4049xw-1795709779656602300'
    diag=['# 输入框格式下的实物常识色与档案赋色','',
        f"Qwen3-14B 按冻结方案准备 {len(rows)} 题，实际自由生成 {report['measured']} 题，其中 {report['eos']} 题自然结束。发现面板用了此前未做过选源试验的全部 13 个绿色、18 个灰色 CoDa 单色类别。这些物体在旧研究中接受过不同的孤立名称问法。重复问法不增加物体数。",'',
        '同一物体保持部位不变，分别询问实物的常见色与复制品的档案色。档案空白、与实物同色或冲突；移动档案位置并更换问题表达。输入框要求直接给一个小写词，只许字母，不加空格或句号。预注册三种读法：严格命中、只看格式、只看色义。只有全部严格格过门才能运行留出及后续干预。银色和灰色分别计数。']
    for stage,g in report['gates'].items():
        d=report['details'][stage]
        diag+=['',('## 发现面板' if stage=='discovery' else '## 留出面板'),'',
            '| 问题 | 严格命中 | 符合小写字段格式 | 色词符合指定来源 |','|---|---:|---:|---:|']
        for label,k in [('全部','all'),('空档问实物','usual/empty'),('同色档问实物','usual/same'),('同色档问复制品','card/same'),('异色档问实物','usual/opposite'),('异色档问复制品','card/opposite')]:
            z=d['counts'][k];diag.append(f"| {label} | {z['strict']}/{z['n']} | {z['format']}/{z['n']} | {z['lexical']}/{z['n']} |")
        diag+=['','每道题按实际指定的来源评分。下面按真实参照色列出诊断，所有分母均含两种问法和两个档案位置。','',
            '| 实物参照色 | 空档问实物 | 异色档问实物 | 异色档问复制品 |','|---|---:|---:|---:|']
        for col in ['green','gray']:
            sc=[d['counts'][col+'/'+arm] for arm in ('usual/empty','usual/opposite','card/opposite')]
            diag.append('| '+' | '.join([col]+[f"{z['strict']}/{z['n']}" for z in sc])+' |')
        checks=lambda x:sum(a['passed'] for a in x['cells'].values())
        diag+=['',f"含异色卡同物体双向配对在内的 48 项细分检查，严格通过 {checks(g)} 项，格式通过 {checks(d['secondary_gates']['format_ok'])} 项，词义通过 {checks(d['secondary_gates']['lexical_correct'])} 项。"]
        bad=Counter()
        for r in rows:
            if r['cohort']==stage and r.get('correct') is False:bad[(r['expected'],r['output'])]+=1
        if bad:
            diag+=['','出现最多的参照与实际回答差异','']
            for (expected,word),n in bad.most_common(6):
                ex=next(r for r in rows if r['cohort']==stage and r.get('output')==word and r['expected']==expected and r['correct'] is False)
                diag.append(f"- 参照 {expected}，回答 {json.dumps(word,ensure_ascii=False)}，共 {n} 题。例如 {ex['part']}。")
    diag+=['','## 电路结论与复核','']
    if report['stopped_at']:
        diag+= [f"联合门在 {report['stopped_at']} 阶段停止。{len(rows)-report['measured']} 道本版本题保留缺测原因，干预数为 {report['edited']}。本轮没有取得 B39 绿组跨选源的因果确认。"]
    else:
        c=report['causal'];diag+= [f"绿色组干预 {report['edited']} 题，24 个预先指定的比较中 {sum(x['passed'] for x in c['cells'].values())} 个过门。完整结果与未匹配剂量保存在 conclusion.json 和逐题记录。"]
    diag+=['','之前的 320 题每题都带句号；本批更改了格式说明，也改用新的发现物体。两批之间的差异不能单独归因于提示中的某一句话。参考分布标在整个物类上，金属部位、成熟度、照片数量可能限制其解释。','',
        '原生读出为回答前最后一个输入 token 的 B39。每题保存全部 17,408 个 G、U、A，Aᵢ = SiLU(Gᵢ) × Uᵢ，同时保存注意力后及块末残差。3D 选中 32 个冻结绿色单元和 U16269。'+
        f"逐一对齐 {values:,} 个可见原值、全部题干、读出位置、自由生成 token，并在浏览器检查锁定色标和空态。",'',
        '本轮为 '+rid+'，前序完整选源协议为 '+record['source_run_id']+'。']
    (out/'表单选色研究总结.md').write_text('\n'.join(diag)+'\n',encoding='utf-8')
    save(out/'replay-audit.json',dict(browser=qa['sample'],values=values,exact=True,expected=byid[qa['sample']]['expected'],output=byid[qa['sample']]['output']))
    manifest=read(w/'archive-files.json')
    pub={'form-source-summary.md':out/'表单选色研究总结.md','form-source-browser.json':out/'browser-check.json','form-source-audit.json':out/'replay-audit.json',
         'form-browser-test.cjs':ROOT/'tests/gpt5/test_object_color_source_view.cjs'}
    if not set(pub)<={a['name'] for a in proof['artifacts']}:
        save(w/'pre-review-receipt.json',proof)
        for n,path in pub.items():
            shutil.copyfile(path,w/n);manifest['files'].append(dict(path=n,role='script' if n.endswith('.cjs') else 'derived',retention='important'))
        save(w/'review-archive-files.json',manifest)
        proof=server.submit(rid,w/'review-archive-files.json','completed',json.dumps(report,ensure_ascii=False),parent_manifest_sha=proof['manifest_sha256'])
    ack=server.request('/runs/'+rid+'/receipt?verify=true');assert proof['receipt_sha256']==ack['receipt_sha256'] and ack['readback_verified']
    index={a['name']:a for a in ack['artifacts']}
    for n in ['questions.jsonl','case_results.jsonl','conclusion.json','object-source-3d.html',*[p.name for p in w.glob('*-B39.npz')],*pub]:
        a=index[n]
        with server.http.open(Request(server.base+'/api/test-archive/objects/'+a['sha256'],headers=server.auth),timeout=180) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(w/n)
    save(out/'closeout.json',dict(run=rid,source=record['source_run_id'],new_validation=record['reason'],receipt=ack['receipt_sha256'],evidence=ack['evidence_status'],
        measured=report['measured'],artifact_count=len(index),values=values,work=str(w.resolve())))
    print(rid,ack['receipt_sha256'],values,flush=True)

if __name__=='__main__':close(Path(sys.argv[1]),Path(sys.argv[2]))
