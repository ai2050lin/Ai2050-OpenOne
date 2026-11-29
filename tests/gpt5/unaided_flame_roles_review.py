"""Replay each measured tensor at its true input token and report each frozen contrast."""
import base64
import json
from pathlib import Path
import numpy as np
from unaided_flame_roles import ROOT,OUT,ENTRY,PARENT,NAMES,read,save,lines,file_sha
from unaided_pear_score import FIELDS,fp

PAGE='物品原值-3D.html'
LABELS={'cultivar':'品种字段','lot':'运输批次字段','inline':'句内名称'}
DESCRIPTORS=['只说葡萄','加种子状态及鲜食用途']

def render(w):
    panel={q['case_id']:q for q in lines(w/'panel.jsonl')}
    rows=lines(w/'case_results.jsonl');checks=[];items=[];lookup=[];scale=0
    files={}
    for r in rows:
        folder=PARENT if r['source'] else w;files.setdefault((folder,r['file']),[]).append(r)
    for (folder,name),group in files.items():
        assert file_sha(folder/name)==read(folder/'native.json')['files'][name]
        with np.load(folder/name,allow_pickle=False) as d:
            for r in group:
                i=r['row'];cid=r['case_id'];q=panel[cid]
                assert d['ids'][i]==(r['source'] or cid)
                # Only offer values at measured positions. Older controls targeted the seed descriptor.
                sites=r['sites'];wanted=q['sites'];extra=sites[:2] if sites!=wanted else []
                positions=wanted+extra;tokens=[q['input_ids'][j] for j in positions]
                encoded={k:[base64.b64encode(d[k][i,sites.index(j)].astype('<u2',copy=False).tobytes()).decode() if j in sites else None for j in positions] for k in FIELDS}
                j=len(items);k=FIELDS[j%len(FIELDS)];p=j%4
                if positions[p] not in sites:p=4
                coord=(271+j*29)%5120
                checks.append(dict(id=cid,position=p,field=k,token=tokens[p],coordinate=coord,value=float(fp(d[k][i,sites.index(positions[p])])[coord])))
                scale=max(scale,max(float(abs(fp(d[k][i])).max()) for k in FIELDS))
                aliases=[NAMES['flame'],NAMES['orbit']] if q['order'] else []
                display=' / '.join(aliases) if aliases else q['name']
                # These are names on a shipping label in some cases; they do not identify the queried fruit.
                desc=LABELS[q['role']]+' · '+DESCRIPTORS[q['descriptor']]
                if q['order']:desc+=' · '+('品种在前' if q['order']=='cultivar-first' else '批次在前')+' · Flame 位于'+LABELS[q['role']]
                summary='首步红减绿 '+format(r['margin'],'+.4f')+'　'+('复用原题 '+r['source'] if r['source'] else '本轮实测')
                if extra:summary+='　旧题实采定位文本 '+str(r['span'])
                items.append(dict(id=cid,name=display,attr=desc,frame=q['frame'],prompt=q['prompt'],raw=r['output'],expected='红与绿',ended=r['eos'],
                    pos=positions,tokens=tokens,fields=encoded,label=summary))
                lookup.append(dict(id=cid,name=display,aliases=aliases,measured=True))
    assert len(items)==len({r['id'] for r in items})==len(panel)
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8')
    page=page.replace('回答语言与典型色','葡萄品种名与运输批次').replace('物名末','标签前').replace('提问中的颜色词','标签末').replace('回答语言指令','问题末')
    page=page.replace('<option>回答前','<option selected>回答前').replace('回答前</option></select>','回答前</option><option>旧题原采文本前</option><option>旧题原采文本末</option></select>')
    page=page.replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">').replace('人类典型色 ','比较色词 ')
    old="f=el('field').value,z=unpack(r.fields[f][p]);"
    assert old in page
    page=page.replace(old,"f=el('field').value;if(!r.fields[f][p]){Plotly.purge(fig);fig.textContent='无';el('details').textContent=r.prompt+'\\n无，此题的原场未在这个定位点采集。';fig.dataset.ready='missing/'+r.id+'/'+p;return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-check.json',dict(n=len(items),page=PAGE,checks=checks,scale=scale))
    save(w/'lookup.json',lookup)
    report(w)

def report(w):
    result=read(w/'conclusion.json');rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    con=lines(w/'contrasts.jsonl')
    doc=['# 同一个葡萄名写在品种栏和运输批次栏，模型一样选红吗？','',
        f"本地 Qwen3-14B 固定 BF16 快照，新测 {result['new']} 条，复用上轮 {result['reused']} 条，同一输入只计一次。新增自然终止 {result['new_ended']} 条，合计 {result['ended']}/{len(rows)}。每题从空对话开始，模型只看文字。实物参照、备选答案、色词和照片均未提供给模型。原场取第一次生成前。",'',
        '两种问法都让模型自由说出成熟新鲜葡萄的外皮颜色。两个标签头在分词后等长，同一标签值的输入长度、绝对位置、到答案的 token 数一致。Orbit Seedless 是人为设定的中性对照，Torch Seedless 是与火有关的词面对照。F32-137 是同品种真实育种编号，Superior Seedless 是另一绿色鲜食品种的商品名，Emperor 是另一红色品种。仅真实参照用于评估物品；批次标签没有声明葡萄的真实品种。','',
        '|条件|品种栏 Flame / Orbit|批次栏 Flame / Orbit|品种栏相对增量|批次栏相对增量|两栏增量差|批次栏 Flame 单词 / Orbit 单词|批次栏 Torch Seedless|',
        '|---|---|---|---:|---:|---:|---|---|']
    def answer(key,role,d,f):return rows[f'{key}/{role}/{d}/{f}']['output']
    def pair(keys,role,d,f):return ' / '.join(answer(k,role,d,f) for k in keys)
    for c in con:
        d,f=c['descriptor'],c['frame'];pair0=('flame','orbit')
        doc.append(f"|{DESCRIPTORS[d]}，问法 {f+1}|{pair(pair0,'cultivar',d,f)}|{pair(pair0,'lot',d,f)}|{c['cultivar']['delta']:+.3f}|{c['lot']['delta']:+.3f}|{c['interaction']:+.3f}|{pair(('word_flame','word_orbit'),'lot',d,f)}|{answer('torch','lot',d,f)}|")
    doc+=['','同一输入的首步分差 M 是红色词元各写法的 logsumexp 减去绿色各写法的 logsumexp。表中增量是同一栏内 M(Flame Seedless) − M(Orbit Seedless)，两栏增量差再减去批次栏的相应值。数值用整个首步词表独立复算。0.5 logit 是运行前定的实用阈值；完整答词、仅小写词元和所有失败格均另存。','',
          '## 保持两个名字同时在场，交换它们的角色','',
          '|种子和用途提示|问法|字段顺序|Flame 放品种栏|Flame 放批次栏|红减绿的变化|当格过门|','|---|---:|---|---|---|---:|---|']
    for c in con:
        for z in c['swaps']:
            a,b=z['outputs'];doc.append(f"|{DESCRIPTORS[c['descriptor']]}|{c['frame']+1}|{('品种在前' if z['order']=='cultivar-first' else '批次在前')}|{a}|{b}|{z['delta']:+.3f}|{('是' if z['passed'] else '否')}|")
    doc+=['','交换题中所有词元及其出现次数完全相同，只交换两个等长名字，同格实际改变两个词元位置。顺序反过来单独检验。每个格子属于同一个主要品种，问法和顺序都不能充当不同物体。','',
          '## 逐名对照','',
          '|名称|只说葡萄 · 句内 / 品种 / 批次|加种子和鲜食 · 句内 / 品种 / 批次|','|---|---|---|']
    for k,v in NAMES.items():
        def text(d):return '；'.join('/'.join(answer(k,r,d,f) for f in (0,1)) for r in ('inline','cultivar','lot'))
        doc.append(f'|{v}|{text(0)}|{text(1)}|')
    doc+=['','每一栏内依次列问法一和问法二。行内名字含有 Seedless 时，加类别描述会重复这个词；因此不能把行内和题首的差异全归因于位置。旧未指明品种题的前两个原场采集在种子描述附近，本回放单列旧采集点，未采到的名称位置显示“无”。','',
          '|条件|单栏按角色改选|双栏交换也按角色改选|批次里完整名字足以促红|批次里单词与 Torch 都迁移|','|---|---|---|---|']
    for desc,g in result['gates'].items():
        doc.append('|'+DESCRIPTORS[int(desc)]+'|'+'|'.join('过门' if g[k] else '未过' for k in ('role','swap','lot','words'))+'|')
    doc+=['','同一条成功表现既可能来自熟悉的品种名，也可能来自普通词的联想或字段的语用含义。这是同一作物内的发现性试验。两项封存的品种和新问法均未启用，原有的独立物对门仍关闭；本轮原场能核对状态，尚无权重或神经元定位的因果证据。','',
          '[逐题 3D 回放](物品原值-3D.html) · [逐题完整答案和分数](case_results.jsonl)']
    singles=sum(x['role'] for x in con)
    swaps={order:[s for c in con for s in c['swaps'] if s['order']==order] for order in ('lot-first','cultivar-first')}
    if singles==4 and sum(s['passed'] for s in swaps['lot-first'])==4 and sum(s['passed'] for s in swaps['cultivar-first'])==1:
        doc+=['','## 怎样解释这些结果','',
            '单栏中，四次把 Flame Seedless 写在品种栏都答红，写在等长的运输批次栏都答绿。批次里的这个名字仍令红相对绿的首步得分比中性标签多 4.500 至 6.625，品种栏的增量是 13.875 至 19.750。字段用途改变了这个词对输出的影响。两类题的实际色词和内部得分是不同的证据。','',
            '同时出现两个名字后，批次在前、品种在后时，4/4 组随着两个名字交换而红绿互换；品种在前、批次在后时，仅 1/4 组做到。其余三组里，即便 Flame 只是最后一个批次标签，模型也答红。八次把 Flame 从批次换到品种都提高红相对绿的分差，其中三次只改变优势大小。只看分差会高估稳定辨认品种的程度。','',
            '品种栏只写 Flame 也四次答红，写人为构造的 Torch Seedless 两次答红；写真实编号 F32-137 四次都没有答红。另一实际为红色的 Emperor 品种同样未在品种栏答红。这些结果支持字段、顺序与词义共同影响选色，未能单独确认某个品种的颜色记忆。两个字段用的是各自固定的英文标签，换一种命名方式是否仍有效尚待独立检验。']
    doc+=['','下一阶段转向识别清楚、两个真实标识都不暗示色词的物体。可先对比同类完整晶体的惯用名和化学式，单独核对模型是否认出身份、完整色词是否超出物类默认，以及未见对象的推广。国际化学品安全卡列有高锰酸钾与铬酸钾不同的晶体外观；重铬酸钾有橙到红的范围，应保留多解。此处只核准候选材料，尚无这些对象的新实测，批量测试前仍须中心查重。 [ICSC 0672](https://www.inchem.org/documents/icsc/icsc/eics0672.htm) · [ICSC 1770](https://inchem.org/documents/icsc/icsc/eics1770.htm) · [ICSC 1371](https://www.inchem.org/documents/icsc/icsc/eics1371.htm)']
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

if __name__=='__main__':render(Path(read(OUT/'work.json')['work']))
