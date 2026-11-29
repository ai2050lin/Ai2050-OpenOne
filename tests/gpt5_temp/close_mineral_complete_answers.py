"""Reconcile full-text generations, raw BF16 traces, browser interactions and archive."""
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from mineral_colour_answer import CAP,OUT,classify
from mineral_colour_answer_material import BASE
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
import real_object_color_atlas as B

def close(w,token):
    from transformers import AutoTokenizer,GenerationConfig
    checked_dir(OUT,40*2**20,operation='矿物逐词原生证据复核')
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);end=GenerationConfig.from_pretrained(B.MODEL,local_files_only=True).eos_token_id
    end={end} if isinstance(end,int) else set(end);questions=B.rows(w/'questions.jsonl');results=B.rows(w/'case_results.jsonl')
    qq={q['case_id']:q for q in questions};rr={r['case_id']:r for r in results}
    rep=B.read(w/'conclusion.json');qa=B.read(OUT/'browser-check.json');parent=Path(B.read(BASE/'closeout.json')['work'])
    old={r['case_id']:r for r in B.rows(parent/'case_results.jsonl')};doc=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',(w/'mineral-3d.html').read_text(encoding='utf8'),re.S)[1])
    views={r['id']:r for r in doc['rows']};units=doc['units'];assert qa['cases']==len(qq)==len(rr)==len(views)==len(questions) and not qa['errors']
    assert len(set(units))==len(units)==52
    maxima=np.zeros(3);points=0;prev_count=0;lengths={};orig_raw={};orig_idx={}
    with np.load(parent/'mineral-native.npz') as orig:
        for k in ('g','u','a','post','y'):orig_raw[k]=orig[k]
        orig_idx={str(k):i for i,k in enumerate(orig['ids'])}
    for path in w.glob('*-native.npz'):
        with np.load(path,allow_pickle=False) as storage:
            d={key:storage[key] for key in storage.files}
            assert list(d['units'])==units
            for i,key in enumerate(d['ids']):
                k=str(key);r=rr[k];q=qq[k];v=views[k];ids=r['generated_ids'];n=len(ids);assert k not in lengths;lengths[k]=n
                assert len(ids)==d['lengths'][i] and d['trace'].dtype==np.uint16 and np.all(d['trace'][i,n:]==0)
                assert r['eos']==(ids[-1] in end) and not any(t in end for t in ids[:-1]) and (r['eos'] or n==CAP[q['mode']])
                assert tok.encode(q['actual_input'],add_special_tokens=False)==q['input_ids']
                assert tok.decode(ids[:-1] if r['eos'] else ids,skip_special_tokens=False)==r['output']==v['answer']
                scores=classify(r['output'],r['eos'],q['mode']);assert all(r[name]==value for name,value in scores.items())
                assert v['start']==len(q['input_ids'])-1 and v['token']==q['input_ids'][-1] and v['gen']==ids and v['prompt']==r['input']==q['prompt'] and v['expected']==q['expected']
                assert np.array_equal(np.stack([d[a][i,units] for a in ('g','u','a')],axis=-1),d['trace'][i,0])
                vals=(d['trace'][i,:n].astype(np.uint32)<<16).view(np.float32)
                assert np.array_equal(vals,np.asarray(v['trace'],np.float32));points+=vals.size;maxima=np.maximum(maxima,np.abs(vals).max(axis=(0,1)))
                if q['source_case']:
                    orig=q['source_case'];oldi=orig_idx[orig];assert ids[0]==old[orig]['top'];prev_count+=1
                    for a in orig_raw:assert np.array_equal(d[a][i],orig_raw[a][oldi])
    assert set(lengths)=={k for k,r in rr.items() if not r.get('missing')} and prev_count==106
    assert np.array_equal(maxima,doc['limits'])
    for test in qa['seen']:
        i='GUA'.index(test['field']);assert test['value']==views[test['id']]['trace'][test['step']-1][units.index(5556)][i] and test['limit']==maxima[i]
    for k,r in rr.items():
        if r.get('missing'):assert not views[k]['gen'] and not views[k]['trace'] and views[k]['missing']==r['missing']
    doc=['# 矿物名、句法前缀与最终花色词'.replace('花色词','颜色词'),'',
         '53 个原矿物，每种有两道旧原题和两道新表单。另有 16 个熟悉的非矿物对照、无名对照，以及 22 个新矿物。两个提示中的物种均为同一批。原题首 token 与 106 份首步 G、U、A 和残差从父档案逐位复核。','',
         '|材料 / 色 / 问法（0、1）|题数|首 token 对|首个色词对|有完整首句 / 首句明确答对|自然结束 / 全文明确答对|严格单词对|','|---|---:|---:|---:|---:|---:|---:|']
    for key,v in rep['panels'].items():
        doc.append(f"|{key}|{v['n']}|{v['first_token_hit']}|{v['first_hit']}|{v['sentence_complete']} / {v['sentence_hit']}|{v['eos']} / {v['final_hit']}|{v['strict']}|")
    doc+=['','首个色词可出现在修正、另一颜色的描述或其他物品中。单词表单按原样精确匹配；旧续写仅在自然 EOS 后才评全文的保守正确率。预算截断时，独立检查首个完整句；其余情况保留原文供复核。答案抽取属于预先冻结的启发式，可能漏掉正确的复杂描述。','',
          '参照是指定手标本的肉眼颜色。跨结构组样本在源资料和此前已测矿物之间去重，仍可能有近缘化学关系。不同问法共享物种；新灰组只有 9 种。两种问法的参照正确率和模型能否按格式回答分别计算。','']
    examples=[]
    criteria=[lambda r:r['mode']=='original' and r['sentence_hit'] and not r['first_token_hit'],
              lambda r:r['mode']=='original' and r['contains_target'] and not r['final_hit'],
              lambda r:r['cohort']=='independent' and r['expected']=='gray' and not r['strict'],
              lambda r:r['cohort']=='independent' and r['expected']=='green' and not r['strict']]
    for criterion in criteria:
        candidate=next((r for r in results if not r.get('missing') and criterion(r) and r['case_id'] not in examples),None)
        if candidate:
            r=candidate;examples.append(r['case_id'])
            doc.append(f"- {r['case_id']}，资料为 {r['expected']}。生成「{r['output']}」，"+('自然结束。' if r['eos'] else '达到预算。')+f" [手册资料]({r['source']})")
    doc+=['',f"已核对 {len(lengths)} 条实测轨迹、{sum(lengths.values()):,} 个预测位置及 52 个候选的 {points:,} 个可见 BF16 原值。首位置保存整层 G/U/A，每一后续位置保存冻结候选的 G/U/A。整层注意力和上游因果边本轮无采集。",'',
          '完整性、调节幅度和原生恢复的因果实验证据属于此前常见照片物类。矿物未跨过行为门，保留所有失败与预算截断。']
    report=OUT/'矿物完整回答-结果.md';report.write_text('\n'.join(doc)+'\n',encoding='utf8')
    c=Client(token_file=token);rid=rep['run_id'];pre=B.read(w/'server-receipt.json');ack=c.request('/runs/'+rid+'/receipt?verify=true')
    extra={'mineral-report.md':report,'browser-proof.json':OUT/'browser-check.json','browser-test.cjs':ROOT/'tests/gpt5/test_mineral_colour_answer_view.cjs','replay-audit.py':Path(__file__)}
    if not set(extra)<={a['name'] for a in ack['artifacts']}:
        manifest=B.read(w/'archive-files.json')
        for k,p in extra.items():shutil.copyfile(p,w/k);manifest['files'].append(dict(path=k,role='script' if p.suffix in {'.py','.cjs'} else 'derived',retention='important'))
        save(w/'review-files.json',manifest);ack=c.submit(rid,w/'review-files.json','completed',json.dumps(rep,ensure_ascii=False),parent_manifest_sha=pre['manifest_sha256'])
    receipt=c.request('/runs/'+rid+'/receipt?verify=true');assert receipt['readback_verified'] and receipt['receipt_sha256']==ack['receipt_sha256']
    for a in receipt['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=160) as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(OUT/'closeout.json',dict(work=str(w.resolve()),run=rid,receipt=receipt['receipt_sha256'],evidence=receipt['evidence_status'],artifacts=len(receipt['artifacts']),actual=len(lengths),positions=sum(lengths.values()),verified_values=points,examples=examples))
    print(len(lengths),points,rid,flush=True)

if __name__=='__main__':close(Path(sys.argv[1]),sys.argv[2])
