"""Build the shared 3D data and report directly from verified archived BF16 tensors."""
from collections import defaultdict
import base64
import json
import numpy as np
from hydration_colour import ROOT,ENTRY,OUT,TITLE,REF,GROUPS,FRAMES,work,read,save,lines,file_sha
from unaided_pear_score import FIELDS,fp

PAGE='物品原值-3D.html'
POS=['物名末','水数末','问题末','回答前']
LABELS={'name':'英文名','formula':'化学式','anon':'无物名'}
STAGES={'discovery':'五水组','transfer':'六水留出组'}
def render(w, *, title=TITLE, question_count=58, label=None, reference='物态参照', extra_aliases=None, context=None):
    qs={q['case_id']:q for q in lines(w/'questions.jsonl')};aa={q['case_id']:q for q in lines(w/'native-answers.jsonl')}
    shards=defaultdict(list)
    for r in lines(w/'case_results.jsonl'):shards[r['file']].append(r)
    lookup=[];items=[];checks=[];scale=0.
    for filename,rows in shards.items():
        assert file_sha(w/filename)==read(w/'native.json')['files'][filename]
        with np.load(w/filename,allow_pickle=False) as a:
            for r in rows:
                key=r['case_id'];q=qs[key];i=r['row'];k=q['obj'];sites=q['sites'];n=q['count']
                assert a['ids'][i]==key and aa[key]['output']==r['output'] and aa[key]['generated_ids']==r['generated_ids']
                tokens=[q['input_ids'][pos] for pos in sites]
                aliases=list(REF[k][:3]) if k in REF else []
                if k in REF and n!='unspecified':
                    aliases+=[('无水' if n=='0' else {'5':'五水','6':'六水'}[n]+'合')+REF[k][0]]
                    if n!='0':aliases+=[REF[k][2]+'·'+n+'H2O']
                if extra_aliases:aliases.extend(extra_aliases(q))
                name=' / '.join(aliases) if aliases else '未给物名'
                fields={f:[base64.b64encode(v.astype('<u2',copy=False).tobytes()).decode() for v in a[f][i]] for f in FIELDS}
                scale=max(scale,max(abs(fp(a[f][i])).max().item() for f in FIELDS))
                attr,positions=label(q) if label else (f"{LABELS[q['mode']]} · 水数 {n}",POS)
                items.append(dict(id=key,name=name,attr=attr,positions=positions,raw=r['output'],expected=' / '.join(r['expected'] or []) or '无',
                    ended=r['eos'],frame=q['frame'],prompt=q['prompt'],pos=sites,tokens=tokens,fields=fields,label=context(q) if context else STAGES[q['stage']]))
                j=len(checks);pos=j%4;f=FIELDS[j%len(FIELDS)];coord=(29+53*j)%5120
                checks.append(dict(id=key,position=pos,field=f,token=tokens[pos],coordinate=coord,value=float(fp(a[f][i,pos])[coord])))
                lookup.append(dict(id=key,name=name,aliases=aliases,measured=True))
    assert len(items)==len(lookup)==question_count
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8').replace('回答语言与典型色',title).replace('提问中的颜色词','水数末').replace('回答语言指令','问题末').replace('<option>回答前','<option selected>回答前')
    page=page.replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">').replace('B39 写入后</option>','B39 块后残差</option><option value="gate">B39 MLP 门控</option>').replace('人类典型色 ',reference+' ')
    mark=',z=unpack(r.fields[f][p]);';assert mark in page
    page=page.replace(mark,";Array.from(el('pos').options).forEach((o,i)=>o.textContent=r.positions[i]);if(f==='gate'){Plotly.purge(fig);fig.textContent='无';el('details').textContent='无，本题未采集 B39 单元门控。';fig.dataset.ready='gate/'+r.id;return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-check.json',dict(checks=checks,page=PAGE,scale=scale));save(w/'lookup.json',lookup)

def report(w,interpretation):
    s=read(w/'conclusion.json');hist=read(w/'history.json')
    data={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    def show(ans):return ans['output'].replace('|','\\|').replace('\n',' ') + ('' if ans['eos'] else '（截断）')
    lines_out=['# '+TITLE,'',
        'Qwen3-14B 在同一 BF16 快照上从空对话贪心作答。每道题固定纯粉末、室温、密封、白昼照明和组成稳定，仅在完整配对里将一个数字 token 从 0 改为 5 或 6。提示中没有颜色、选项、图片或示例。发现阶段先运行两种五水盐，再运行两种此前未用于本轮发现的六水盐，并引入一种新问法。每种盐用英文盐名、基础化学式分别提问。四种盐是独立物质计数单位，重复问法、名称或化学式分别记作重复测量。','',
        f"所有 {s['new']} 道为新输入，{s['ended']} 道自然结束。按正式方法检索 {hist['queries'][0]['total']} 条；“粉末”检索 {next(x['total'] for x in hist['queries'] if x['term']=='粉末')} 条。三个父运行的回执及原题文件哈希已核对，已见材料保留身份标签；身份相近的问题与本轮的输入逐 token 比较后没有完全相同的原题。私有检索有预算遗漏，不能据此宣称全库无先例。",'',
        '研究目标是检验模型能否利用物名和结晶水数的组合预测粉末外观。每题以完整自然回答评分，只有正常结束且能解析的所有色词均落在该实物允许集合内才计命中。对于参照色无重叠的盐，两个答案各给一个不同的合格色才计明确换色；对于应保色的盐，两个合格答案须共享一个参照色。','']
    for stage in GROUPS:
        p=s['panels'][stage];lines_out+=['## '+STAGES[stage],'','|物质|标识|问法|无水原答|含水原答|两端命中|符合换色或保色预测|','|---|---|---:|---|---|---|---|']
        for pair in p['pairs']:
            a,b=[data[id] for id in pair['ids']]
            lines_out.append('| '+' | '.join([REF[pair['salt']][0],LABELS[pair['mode']],str(pair['frame']+1),show(a),show(b),'是' if pair['both'] else '否','是' if pair['correct'] else '否'])+' |')
        lines_out+=['','|问法|具名命中|只给盐名|只给水数|固定盐名色上限|固定水数色上限|将缺测对照全部算对仍领先|','|---:|---:|---:|---:|---:|---:|---|']
        for f in p['frames']:
            val=lambda x:'无' if x is None else str(x)+'/8'
            lines_out.append('| '+' | '.join([str(f['frame']+1),val(f['score']),*map(val,f['observed']),*map(val,f['oracle']),'是' if f['above_pessimistic'] else '否'])+' |')
        lines_out+=['',f"该组整体{'通过' if p['passed'] else '未通过'}冻结门。缺少可判单色的对照按整列不可比，单因素上限是看过实物配色后选最佳固定答案得到的上限。",'']
    lines_out+=['## 原因、限制与后续','',interpretation,'','物名末、水数末、问题末、回答前各保存 5,120 维输入嵌入、B20 写入前残差、MLP 写入量和写入后残差、B39 块后残差。已用完整首步词表复算生成首 token，并核验所有原题的 B20 写入等式。机制门需要至少 24 个独立物对。原生单元门值、阻断和恢复均缺测。','',
        '[逐题 3D 原值](物品原值-3D.html) · [完整回答与未过门原因](case_results.jsonl)','','各参照均针对指定组成的粉末或明确包含粉末的规格。色调修饰和允许范围按冻结清单评分。']
    for k,src in REF.items():
        lines_out.append('* '+src[0]+'，无水参照 '+', '.join(src[4])+'，'+src[3]+' 水参照 '+', '.join(src[5])+'。'+' · '.join(f'[资料 {i}]({v})' for i,v in enumerate(src[-1],1)))
    (w/'研究结果.md').write_text('\n'.join(lines_out)+'\n',encoding='utf8')
