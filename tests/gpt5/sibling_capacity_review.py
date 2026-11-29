"""Cross-check heterogeneous archive file formats, capacity bounds, and real-case replay."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from urllib.request import Request
import gzip
import hashlib
import json
import sys

import numpy as np

from sibling_colour_capacity import (COLORS, OUT, ROOT, SIB, SOURCE, FLAG_ID, Client, read, rows, save, file_sha)
from fresh_identity_view import PAGE


def archive_formats(token):
    h=read(OUT/'history.json');source=read(SOURCE/'protocol.json')['acquisition']
    qs=[q for q in rows(OUT/'questions.jsonl') if q['panel']=='photo']
    seq={tuple(q['input_ids']):q for q in qs};texts={q['prompt'] for q in qs}
    client=Client(token_file=token);catalog=read(OUT/'catalog-audit.json')
    counts={r['run']:r.get('matching',0) for r in catalog['runs']}
    files=defaultdict(list)
    for r in h['catalog']:
        if r['tokenizer']!=source['tokenizer_sha256']:continue
        for f in r['files']:
            if f['role']=='questions':files[f['sha']].append((f,r['id']))
    sizes=defaultdict(list)
    for folder in (ROOT/'tests/gpt5/result',ROOT/'tests/glm5/result'):
        for key in sorted({vs[0][0]['name'] for vs in files.values()}):
            for p in folder.rglob(key):sizes[p.stat().st_size].append(p)
    hashes={};audit=[];omitted=Counter()
    for sha,sources in files.items():
        f=sources[0][0];payload=None
        for p in sizes[f['size']]:
            if p not in hashes:hashes[p]=file_sha(p)
            if hashes[p]==sha:payload=p.read_bytes();break
        if payload is None:
            with client.http.open(Request(client.base+'/api/test-archive/objects/'+sha,headers=client.auth),timeout=45) as response:payload=response.read()
        assert hashlib.sha256(payload).hexdigest()==sha and len(payload)==f['size']
        native=f['name']
        if native.endswith('.gz'):payload=gzip.decompress(payload);native=native[:-3]
        blocked={'reserve','reserved','confirm','confirmation','lockbox','lockbox_frame','heldout_frame','held_unopened'}
        def records(o):
            if isinstance(o,list):
                for v in o:yield from records(v)
            elif isinstance(o,dict):
                if any(str(o.get(k,'')).lower() in blocked for k in ('cohort','stage','split','partition')):return
                if any(k in o for k in ('input_ids','actual_input','prompt','question','input','case_id')):yield o
                for k,v in o.items():
                    if k not in blocked and isinstance(v,(dict,list)) and (isinstance(v,dict) or (v and isinstance(v[0],(dict,list)))):
                        yield from records(v)
        if native.endswith('.jsonl'):
            it=(r for line in payload.splitlines() if line.strip() for r in records(json.loads(line)))
        else:it=records(json.loads(payload))
        matches={};text_missing=set();tokenless=0
        for q in it:
            values=q.get('input_ids');txt=q.get('actual_input',q.get('prompt',q.get('input')))
            t=seq.get(tuple(values)) if isinstance(values,list) and all(type(v)==int for v in values) else None
            if not t:
                if isinstance(txt,str) and txt in texts:text_missing.add(q.get('case_id',txt))
                if values is None:tokenless+=1
                continue
            if isinstance(txt,str) and txt!=t['prompt']:continue
            if q.get('noun') and q['noun'].casefold()!=t['noun'].casefold():continue
            matches[q.get('case_id',t['case_id'])]=t['case_id']
        for _,rid in sources:
            assert len(matches)==counts[rid],(rid,len(matches),counts[rid])
        audit.append(dict(name=f['name'],sha=sha,runs=[r for _,r in sources],unique_ids=len(matches),
            target_prompts=len(set(matches.values())),text_without_verified_input=len(text_missing),no_ids_rows=tokenless))
        omitted[f['name']]+=1
    save(OUT/'format-audit.json',dict(verified_files=len(audit),formats=dict(omitted),checks=audit))
    print('Decoded archive file types and verified exact-input joins',dict(omitted),flush=True)


def options_from_text(t):
    t=t.lower().lstrip()
    if '\ufffd' in t or not t:return set(COLORS)
    word=t.rstrip()
    lex=[(name,a) for name in COLORS for a in ([name,'grey'] if name=='gray' else [name])]
    if t!=word:return {name for name,a in lex if a==word}
    return {name for name,a in lex if a[:len(t)]==t}


def validate():
    rs=rows(OUT/'case_results.jsonl');by_id={r['case_id']:r for r in rs};gs=rows(OUT/'pairs.jsonl')
    info=read(OUT/'conclusion.json');catalog=read(OUT/'catalog-audit.json')
    assert len(rs)==info['cases']==len(by_id)
    special=json.loads((ROOT/'models/hf/Qwen3-14B/tokenizer_config.json').read_bytes())['added_tokens_decoder']
    special={int(k) for k,v in special.items() if v.get('special')}
    colour_slots=defaultdict(Counter)
    for r in rs:
        predicted=set() if r['top'] in special else options_from_text(r['raw_token'])
        assert set(r['prefix_options'])==predicted
        if r['completion'] is None:assert r['possible']==r['prefix_options']
        else:
            c=r['completion'];assert c['ids'][0]==r['top'] and c['ids'][-1] in special
            exact=c['text'].strip().lower().replace('grey','gray')
            assert r['possible']==([exact] if exact in COLORS else [])
        if r['panel']=='photo':
            assert abs(sum(r['held_mass'])-round(sum(r['held_mass'])))<1e-7
            assert COLORS[int(np.argmax(r['train_mass']))]==r['reference']
            if r['frame']==0:colour_slots[r['reference']][r['family']]+=1
    fc=Counter();ref=Counter();dm=Counter();examples={};photos=[r for r in rs if r['panel']=='photo']
    for g in gs:
        panel=g['panel'];group=[by_id[k] for k in g['cases']]
        assert [r['frame'] for r in group]==[0,0,1,1]
        key='same' if group[0]['reference']==group[1]['reference'] else 'different';ref[panel+'_'+key]+=1
        if panel=='photo':
            if group[0]['strict']:ref['photo_strict']+=1
            if g['all_upper']['name']:examples['possible_photo']=g['cases']
            if any(not r['possible'] for r in group):ref['photo_has_incompatible_prefix']+=1
        for axis,cols in [('all',COLORS),('white_yellow',['white','yellow'])]:
            for basis in ('upper','actual'):
                if basis=='actual' and any(r['completion'] is None for r in group):
                    assert axis+'_'+basis not in g;continue
                valid=lambda pattern:any(all(word in r['possible'] for word,r in zip(pattern(x,y),group)) for x,y in permutations(cols,2))
                op={'name':valid(lambda a,b:(a,b,a,b)),'frame':valid(lambda a,b:(a,a,b,b))}
                assert op==g[axis+'_'+basis]
                for k,v in op.items():fc[panel,axis,basis,k]+=v
        if panel=='flag':
            if all(r['completion'] for r in group):
                if all(r['completion']['colour']==r['reference'] for r in group):dm['both_true_both_frames']+=1
                if g['all_actual']['name'] and any(r['completion']['colour']!=r['reference'] for r in group):
                    examples.setdefault('wrong_flag',g['cases']);dm['name_with_error']+=1
                elif g['all_actual']['name']:examples.setdefault('correct_flag',g['cases'])
    for panel,c in info['capacity'].items():
        for axis,v in c.items():
            for basis,metrics in v.items():
                for k in ('frame','name'):assert metrics[k+'_pairs']==fc[panel,axis,basis,k]
    right={r['case_id']:r for r in photos if r['frame']==0}
    held_photos=set();instances=set()
    with gzip.open(SIB/'held-image-evidence.tsv.gz','rt',encoding='utf8') as stream:
        import csv
        known={r['member'] for r in right.values()}
        for line in csv.DictReader(stream,delimiter='\t'):
            if line['synset'] in known:
                held_photos.add(line['image_id']);instances.add((line['image_id'],line['object_id']))
    assert len(instances)==round(sum(sum(r['held_mass']) for r in right.values()))
    pairs_cross=sum(a*b for group in colour_slots.values() for i,a in enumerate(group.values()) for b in list(group.values())[i+1:])
    held_digest=file_sha(SIB/'held-image-evidence.tsv.gz')
    held_entry=next(a for a in read(SIB/'server-receipt.json')['artifacts'] if a['name']=='held-image-evidence.tsv.gz')
    assert held_digest==held_entry['sha256']
    sizes=dict(prompts=len(photos),active=int(sum(bool(r['possible']) for r in photos)),images=len(held_photos),instances=len(instances),
        cross_parent_same_modal=pairs_cross,reference=dict(ref),flags=dict(dm),examples=examples,first_tokens=Counter(r['raw_token'] for r in photos),
        snapshot_runs=len(catalog['runs']),catalog_status=Counter(r['state'] for r in catalog['runs']),
        exact_run_hits=sum(r.get('matching',0)>0 for r in catalog['runs']),examined_question_objects=catalog['distinct_questions'],photo_evidence_sha256=held_digest,
        distinct_text_only=sum(a['text_without_verified_input'] for a in read(OUT/'format-audit.json')['checks']))
    save(OUT/'validation.json',sizes)
    return info,sizes,rs,gs


def view(rs,gs):
    items=[];by_id={r['case_id']:r for r in rs}
    for g in gs:
        for case in g['cases']:
            r=by_id[case];group=[by_id[k] for k in g['cases']]
            records=[]
            for slot,row in enumerate(group):
                for i,c in enumerate(COLORS):
                    records.append([slot,i,int(c in row['possible']),row['name']+' · '+str(row['frame']+1)+' · '+c])
            c=r['completion'];items.append(dict(id=case,name=r['name']+' · 问法 '+str(r['frame']+1),aliases=[r['name'],r['member']],
                panel=r['panel'],points=records,text=f"资料色 {r['reference']}　首 token {r['raw_token']!r}（ID {r['top']}）　完整输出 "+(repr(c['text']) if c else '无 · '+r['missing']),
                source=[dict(id=x['case_id'],name=x['name'],input=x['input'],first_id=x['top'],first_text=x['raw_token'],
                    completion=x['completion'],possible=x['possible'],reference=x['reference'],photo_values=x.get('held_mass'),
                    training=x.get('train_mass'),colors=COLORS) for x in group]))
    from fresh_identity_view import render
    render(OUT,items,'真实物品完整颜色回答的材料容量',['A问一、B问一、A问二、B问二','基本色索引','可能或已确认（0/1）'])
    path=OUT/PAGE;html=path.read_text('utf8')
    html=html.replace('逐照片原始观察','本对四道原题、原始首词与完整生成').replace('cmin:0,cmax:r.source?4:10','cmin:0,cmax:1')
    html=html.replace("JSON.stringify({colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source},null,1)","JSON.stringify(r.source,null,1)")
    path.write_text(html,encoding='utf8')
    check=read(OUT/'view-check.json')
    demo=[next(i for i in items if i['panel']==panel) for panel in ('photo','flag')]
    check['panels']=[dict(id=i['id'],raw=i['points'][0],text=i['text'],source=i['source'][0]) for i in demo]
    save(OUT/'view-check.json',check)


def report(info,v,rs,gs):
    by={r['case_id']:r for r in rs};examples=v['examples']
    def sentence(ids):
        a,b,c,d=[by[x] for x in ids]
        value=lambda r:repr(r['completion']['text'] if r['completion'] else r['raw_token'])
        return f"{a['name']} 与 {b['name']}，资料色 {a['reference']}、{b['reference']}；问法一 {value(a)}、{value(b)}，问法二 {value(c)}、{value(d)}"
    def summary(panel,axis,basis):
        x=info['capacity'][panel][axis][basis]
        return f"{x['name_pairs']} 对（{x['name_families']} 个家族）|{x['frame_pairs']} 对（{x['frame_families']} 个家族）"
    txt=f"""# 哪些非植物物名原题有能力区分身份选色与问法换色？

已曝光的非植物照片物名和固定旗角给出了不同的答案。照片原题只留首词，原前缀和原首词保持不变时，两种问法下按物名稳定分出任意两色最多只有一对，两物名同时随问法换色的上界为零。另一个真实旗角面板有完整生成，其中多对稳定随旗名答不同颜色，却没有一对随单纯换问法同步换色。通过本轮容量判定没有必要为这一严格行为目标再跑照片原题；它们仍可研究连续分差。

## 原题、外部参照与口径

按 WordNet 上位类预先配对，每个父类只保留一对。原始发现面板 51 对，仅纳入两个子类均有可追溯制品或动物祖先、均至少有五张发现面板的评估照片者，符合 34 个父类、68 个词义、136 道原题。15 对超出本次分类范围，2 对的照片数量不足。参考色为本子类训练照片的众数；多色实例按色数平分权重。本次 68 个词义的留出图涉及 {v['images']:,} 张、{v['instances']:,} 个不同实例。同父类同参考色 {v['reference'].get('photo_same',0)} 对，异色 {v['reference'].get('photo_different',0)} 对，原方案严格异色 {v['reference'].get('photo_strict',0)} 对。跨父类但训练众数相同共有 {v['cross_parent_same_modal']} 个词义组合；这些组合大量复用同一物类，不能充当独立对数。旗帜取已冻结的同图样家族异色配对，只问左上靠旗杆一角，两种问法均无颜色提示。同一旗角与不同观察位置分开登记。

## 完整回答和首词上界

完整答案须从同一前缀自由生成，到达原生结束符后只保留一个基本色词（容许首尾空白、大小写及 grey）。令 S 表示与已生成前缀相容的色词集合。如果首 token 是冒号，后续任何续写都无法使整段成为单个色词；如果首词是 ' white'，仍不能断定下一步就会结束。A、B 两名及两问法形成四格。若 A 在两问法的可能色取交集，B 同理，两者能各取不同色，才有可能形成随名字稳定分色；将名字和问法互换便得到同步换色的上界。另用枚举有序色对复核所有四格。在只存首词的 {v['prompts']} 条中，{v['active']} 条仍容许至少一个完整基本色词。完整回答缺测的物名不作为实测失败。

|材料和参照|稳定随名字分出两色|两名同步随问法换色|
|---|---:|---:|
|照片，任意基本色，34 对的首词上界|{summary('photo','all','upper')}|
|照片，仅白黄，首词上界|{summary('photo','white_yellow','upper')}|
|旗角，18 对、7 个图样家族，完整回答|{summary('flag','all','actual')}|
|旗角，仅白黄，完整回答|{summary('flag','white_yellow','actual')}|

照片中保留可能性的例子是 {sentence(examples['possible_photo'])}。所列四项均是首 token。本轮检索到了 {info['photo_complete']}/{v['prompts']} 个符合 EOS、原生首 token、逐 token 解码以及原题核验的照片完整回答。旗角 {info['flag_complete']}/72 条完整回答可复用；{v['flags'].get('both_true_both_frames',0)} 对两名两问都答对资料色，另有 {v['flags'].get('name_with_error',0)} 对稳定分色却至少一名答错。例子：{sentence(examples.get('wrong_flag',examples.get('correct_flag')))}。两类行为各至少 8 个互不重用家族、总体至少 26 个的门未通过。输出分数移动、多个颜色的续写和同一物品两个不同部位是不同的终点。

## 归档覆盖与下一项

中心同快照共 {v['snapshot_runs']} 条登记，{v['catalog_status'].get('tokenizer mismatch',0)} 条词表指纹不匹配，{v['catalog_status'].get('no published question artifact',0)} 条没有可用题包。可比的 {v['catalog_status']['compared']} 条中，按归档文件 SHA 去重后共 {v['examined_question_objects']} 个题包，以 JSON、JSONL 或 gzip 的实际格式独立核对；{v['exact_run_hits']} 个运行含完全一致的照片原输入。除逐题匹配以外，矿物旧续写、旗角、旗带及照片选色曾在中心登记，不同物品类别、部位、模板和只读首词均另列。未发布产物及词表不明的资料无法认证。重复引用同一原输入和输出不增加一个样本。冻结与脚本见本运行 {info['run']}，父运行 {info['source']} 和 {FLAG_ID}。保留每题真实首 token、完整序列或缺测原因。无新增模型推理、原生干预或物类机制确认。

下一阶段应另行预注册连续竞争分差，在有实物照片分布的同类异色和异类同色词义上，比较自己物名、同类交换、类先验和匹配随机部件，按完整语义家族且跨问法做预测。连续分差可以检验名字对选词偏好的贡献，物类知识要再与真实资料色和强基线比较。已有离散换色规则维持原判；在独立材料给出足够实际翻词之后再做机制确认。旧旗角和照片原题都仅作发现，不重新打开旧保留组。

[原题、首词与可能色的逐项 3D]({PAGE}) · [每题完整回答与缺测原因](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(txt,encoding='utf8')


if __name__=='__main__':
    if sys.argv[1]=='archive-formats':archive_formats(sys.argv[2])
    else:
        info,v,rs,gs=validate();view(rs,gs);report(info,v,rs,gs)
