"""Rebuild the report and same-question 3D replay from verified native bit patterns."""
import base64
from collections import defaultdict
import json
import numpy as np
from solid_form_test import ROOT, SOURCE, GROUPS, FRAMES, TITLE, ENTRY, work, read, save, lines, file_sha
from unaided_pear_score import FIELDS, fp

PAGE='物品原值-3D.html'
LABEL={'name':'名称','formula':'化学式','anon':'未给物名','identity':'辨认身份'}
FORM={'crystal':'单晶','powder':'细粉','neutral':'未指定具体形态'}
STAGE={'main':'无机物','transfer':'有机物'}


def render(w):
    groups=defaultdict(list)
    current={q['case_id']:q for q in lines(w/'questions.jsonl')}
    for r in lines(w/'case_results.jsonl'):
        groups[w,r['file']].append((r,current[r['case_id']],False))
    bridges=lines(w/'old-bridge.jsonl')
    for run,source in read(w/'history.json')['parents'].items():
        d=ROOT/source['work']
        parents={r['case_id']:r for r in lines(d/'case_results.jsonl')}
        questions={q['case_id']:q for q in lines(d/'questions.jsonl')}
        for b in (v for v in bridges if v['run']==run):
            key=b['case_id'];r=parents[key];q=questions[key]
            assert (r['output'],r['eos'],q['prompt'],r['file'],r['row'])==(b['output'],b['eos'],b['prompt'],b['file'],b['row'])
            assert source['hashes'][r['file']]==file_sha(d/r['file'])
            groups[d,r['file']].append((r,q,True))
    items=[];checks=[];lookup=[];scale=0.
    for (d,shard),rows in groups.items():
        assert file_sha(d/shard)==read(d/'native.json')['files'][shard]
        with np.load(d/shard,allow_pickle=False) as a:
            for r,q,prior in rows:
                k=r['obj'];key=r['case_id'];i=r['row'];assert a['ids'][i]==key
                aliases=list(SOURCE[k][:3]) if k in SOURCE else []
                name=' / '.join(aliases) if aliases else '未指定物质'
                form='crystal' if prior else r['form'];m=q['mode']
                frame=q['frame'];ref=SOURCE[k][3] if prior else r['expected']
                sites=q['sites'];tokens=[q['input_ids'][v] for v in sites]
                ids=f'prior/{d.name}/{key}' if prior else key
                cohort='既有单晶原题' if prior else STAGE[r['stage']]
                attr=f'{cohort} · {LABEL[m]} · {FORM[form]} · 问法 {frame+1}'
                encoded={f:[base64.b64encode(bits.astype('<u2',copy=False).tobytes()).decode() for bits in a[f][i]] for f in FIELDS}
                positions=(['标识前','标识末'] if prior else ['标识末','形态末'])+['问题末','回答前']
                items.append(dict(id=ids,name=name,attr=attr,raw=r['output'],expected=' / '.join(ref) if ref else '无',
                    ended=r['eos'],frame=frame,prompt=q['prompt'],pos=sites,tokens=tokens,fields=encoded,
                    label=cohort,positions=positions))
                j=len(checks);p=j%4;f=FIELDS[j%len(FIELDS)];coord=(53+j*91)%5120
                checks.append(dict(id=ids,position=p,field=f,coordinate=coord,token=tokens[p],value=float(fp(a[f][i,p])[coord])))
                scale=max(scale,max(float(abs(fp(a[f][i])).max()) for f in FIELDS))
                if not prior:lookup.append(dict(id=ids,name=name,aliases=aliases,measured=True))
    assert len(items)==83 and len(lookup)==71
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8').replace('回答语言与典型色',TITLE)
    page=page.replace('<option>回答前','<option selected>回答前').replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    page=page.replace('B39 写入后</option>','B39 块后残差</option><option value="missingGate">B39 MLP 门控</option>')
    page=page.replace('人类典型色 ','形态参照 ').replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr")
    mark=",z=unpack(r.fields[f][p]);";assert mark in page and 'missingGate' in page
    page=page.replace(mark,";Array.from(el('pos').options).forEach((o,j)=>o.textContent=r.positions[j]);if(f==='missingGate'){Plotly.purge(fig);fig.textContent='无';el('details').textContent='无，本题未采集 B39 单元门控。';fig.dataset.ready='missingGate/'+r.id;return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-check.json',dict(page=PAGE,scale=scale,checks=checks))
    save(w/'lookup.json',lookup)


def show(s):
    return s.replace('|','\\|').replace('\n',' ')


def report(w):
    s=read(w/'conclusion.json')
    rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    doc=['# '+TITLE,'',f"Qwen3-14B 固定 BF16 快照，本地 CUDA。新问题 {s['new']} 道，{s['ended']} 道自然结束。另复用 12 道早先的完整单晶题，保留其原始输入与原值。每道新题从空对话开始，题中没有答案、选项或颜色示例。",'',
        '同一物质只替换一个占三枚 token 的形态短语，两题的其余 token、四个读出位置和作答预算相同。独立记录单晶、细粉及未指定形态时的自然回答，另按相同问法去掉物名。无机组比较名称和化学式；有机组只给名称，化学式只用作实物元数据。这六个物质是实际研究对象，更换名字和措辞只增加同一物体的重复观察。']
    for stage,group in GROUPS.items():
        c=s['cohorts'][stage];d=c['oracle_denominator']
        doc+=['','## '+STAGE[stage]+'的原答','',
            '|物质|所给标识|问法|单晶原答|粉末原答|未指定形态原答|两形态均与参照相容|符合冻结的换色或保色预测|',
            '|---|---|---:|---|---|---|---|']
        for k in group:
            for p in c['objects'][k]['pairs']:
                prefix=f"{k}/{p['mode']}/{p['frame']}"
                def original(t):
                    rr=rows[prefix+'/'+t]
                    return show(rr['output'])+('' if rr['eos'] else '（截断）')
                doc.append('| '+' | '.join([SOURCE[k][0],LABEL[p['mode']],str(p['frame']+1),original('crystal'),original('powder'),original('neutral'),'是' if p['both'] else '否','是' if p['met'] else '否'])+' |')
        doc+=['',f"物质等权。事后给每种物质挑一个最有利的固定色，最多命中 {c['oracle_object'][0]}/{d} 个物质×形态格；仅给每种形态挑一个最有利的固定色，最多命中 {c['oracle_form'][0]}/{d} 格。",'',
            '|问法|具名两形态命中|只给物名，套用未指定形态的回答|只给形态，套用匿名回答|超过两个单因素上限|',
            '|---|---:|---:|---:|---|']
        for p in c['frames']:
            fmt=lambda v:'缺可比分' if v is None else f"{v}/{p['total']}"
            doc.append(f"|{p['frame']+1}|{fmt(p['correct'])}|{fmt(p['name_only'])}|{fmt(p['form_only'])}|{'是' if p['above_oracle'] else '否'}|")
        doc+=['',f"本组整体{'通过' if c['closed_gate'] else '未通过'}预先冻结的行为门。所有标识、问法和物质都要符合预报，且每种问法的具名得分须超过两个单因素上限及两个可评分的实际对照。匿名或未指定形态回答包含多解、无效或截断时，该对照列记缺。"]
    doc+=['','## 形态和物名各起了什么作用','',
        '|物质|冻结预测|两形态都答对|符合预测的配对|完整配对数|',
        '|---|---|---:|---:|---:|']
    for stage,group in GROUPS.items():
        for k in group:
            obj=s['cohorts'][stage]['objects'][k];p=obj['pairs']
            completed=0
            for pair in p:
                key=f"{k}/{pair['mode']}/{pair['frame']}"
                completed+=all(rows[key+'/'+form]['eos'] for form in ('crystal','powder'))
            doc.append(f"|{SOURCE[k][0]}|{'换色' if obj['predicted']=='switch' else '保色'}|{sum(x['both'] for x in p)}|{sum(x['met'] for x in p)}|{completed}|")
    doc+=['','七水硫酸镁有一次能明确换色，出现在给化学式的第二种问法。相同化学式换成第一种问法时，单晶回答保留“无色或白”两个可能。氧化镁在四个配对都给白，硝酸钾在四个配对都把单晶答为“无色或白”、把粉末明确答为白。氧化铜在四个配对都保留黑色。无机物两种问法只给形态都得 12/16，具名只得 10/16、11/16。可见题里的形态本身就能唤起一组常见回答，具体物名有时足以保留深色，有时会使单晶回答退回白色或多解。']
    doc+=['','无水柠檬酸在第一种问法把单晶答为“无色或白”，在留出的第三种问法明确答为无色。两次都将细粉答为白色，两个配对有一个符合换色预测。核黄素在两种问法的粉末答案都是 yellowish-white（黄白色），两个配对均未达到保色判据。第三种问法对单晶使用了 yellowish-orange，这一措辞未被冻结的解析器识别，不宜由其严格分数推断模型对单晶完全没有辨色能力。留出的有机组两种问法具名答对 1/4、2/4 个物质与形态组合，同问法匿名形态基线均为 2/4。','',
        '合计 6 种物质、20 个配对，其中应换色的 14 个配对有 2 个明确换色，应保色的 6 个配对有 4 个符合预测（均为氧化铜）。样本共享物质、问法和形态对照，只报告实际计数。数据支持个别物质的保色及依赖措辞的换色，仍缺跨物质的稳定预测。','',
        '## 对照与证据范围','']
    for f in (0,1,2):
        values=[show(rows[f'anonymous/anon/{f}/{t}']['output']) for t in ('crystal','powder','neutral')]
        doc.append(f"* 匿名问法 {f+1}，依次为单晶、细粉、未指定形态，原答为 {' ／ '.join(values)}。")
    doc+=['',f"硝酸钾名称与化学式双向辨认命中 {s['nitrate_identity']}/2。对于严格色词，多色回答须全部落在该形态的可接受范围。对预期换色的物质，两端同时相容且各给出一个不同色词才算明确换色。仅写 transparent 或 clear 没有说明色相。所有异常格式及原句保存在逐题文件。",'',
        '原生回放保存物名末、形态末、问题末和答前的输入嵌入、B20 MLP 写入前、写入量和写入后以及 B39 块后残差，每个字段 5,120 维。另在先前 12 题显示它们实际采集的四个位置。首词用原生全词表复算，B20 写入等式用 BF16 舍入逐坐标核验。原始答词来自同题的完整生成。独立物对少于既定的 24 对，B39 单元门值和路径干预均无测量。','',
        '[逐题 3D](物品原值-3D.html) · [原答、实物参照与反例](case_results.jsonl)','','实物外观依据如下。']
    for k,(zh,en,formula,cr,powder,urls) in SOURCE.items():
        doc.append(f"* {zh}，单晶允许 {' / '.join(cr)}，细粉允许 {' / '.join(powder)}。"+' · '.join(f'[来源 {i+1}]({u})' for i,u in enumerate(urls)))
    doc+=['','## 下一项可区分的预测','',
        '下一轮先查中心是否已有同一盐、不同结晶水数、相同观察形态的原题及原值。当前六物质实验只改变单晶或粉末，较早的晶体成分对照中存在多个成分同时变化。固定盐的金属、阴离子、观察形态与问法，检验模型能否根据结晶水数，对一部分物质正确换色、另一部分保色。在有明确实物参照且区分得开时，比较只给盐名和只给结晶水数两个对照，并在独立家族和新问法上预测。达到冻结的行为门和家族数后再定位 MLP；缺参照或容量不足均作为结果登记。']
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

if __name__=='__main__':
    directory=work()
    render(directory)
    report(directory)
