"""Show the four frozen conditions with their actual answers and native coordinates."""
from hydration_review import PAGE,POS,render as native_replay
from powder_name import TITLE,REF,FRAMES,GROUPS,fullname,read,lines

DESCRIPTION={'A':'基础盐名＋水数','B':'完整名称＋未指定水数','C':'完整名称＋匹配水数','D':'基础盐名＋未指定水数'}
def render(w):
    def label(q):return DESCRIPTION[q['arm']],POS
    def context(q):return ('复用原场' if q['source_run'] else '本轮新测')+'　物名栏 '+q['value']+'　水数栏 '+q['number_field']
    def aliases(q):return [fullname(q['obj'],q['count'])] if q['arm']!='D' else []
    native_replay(w,title=TITLE,question_count=56,label=label,context=context,extra_aliases=aliases,reference='物态参照')

def report(w,interpretation):
    s=read(w/'conclusion.json');by={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    def original(key):return by[key]['output'].replace('|','\\|').replace('\n',' ')+('' if by[key]['eos'] else '（截断）')
    doc=['# '+TITLE,'','四种盐均在前一轮信息完整的辨名题中双向答对。本轮在本地 Qwen3-14B BF16 比较同一组成的两种指认方式，沿用上轮固定粉末、密封、室温条件、贪心生成、完整回答计分和实物参照。模型只看到英文标签、问题和字段，没有候选答案或参照色。查询正式中心并核对五个相关父运行的原题与回执。在这五个开放父运行中，24 个输入、读出位置及原场逐项完全一致，按原样复用。新测 32 道题，每种盐有两个组成和两种旧问法。16 个比较格共享 8 个水数未指定的基础盐名回答。','',
       f"32 道新题中 {s['ended_new']} 道自然结束，累计可回放 56 个不同的真实问题。四种材料都是本对话已曝光的身份。共同问法 1、五水组问法 2 和六水组问法 3 均已在上轮使用。属于已有对象的条件对照。",'',
       '|物质|问法|水数|D 基础名，无水数|A 基础名，有水数|B 全名，无水数|C 全名，有水数|','|---|---:|---:|---|---|---|---|']
    for c in s['cells']:
        doc.append('| '+' | '.join([REF[c['salt']][0],str(c['frame']+1),c['count'],*[original(c[a]) for a in 'DABC']])+' |')
    doc+=['','## 名称对不同物质的作用','','|物质|基础名＋水数命中|全名单独命中|全名＋水数命中|全名单独，两形态均按预测|全名＋水数，两形态均按预测|','|---|---:|---:|---:|---:|---:|']
    for k in REF:
        v=s['salts'][k];doc.append('| '+' | '.join([REF[k][0],*[str(v['hits'][a])+'/4' for a in 'ABC'],*[str(sum(p[a] for p in v['pairs'].values()))+'/2' for a in 'BC']])+' |')
    doc+=['','每种盐等权。若应换色，两端须各有一个符合实物范围的颜色且互相不同；若应保色，两端合格回答须有共同色。两阶段的逐问法对照维持原判据，少给水数的 D 只作默认回答，按同一格实物参照计算对照分，多色或不完整时总体不可比。','',
      '|组别与问法|A|B|C|盐名默认 D|只给水数|固定盐名色上限|固定水数色上限|通过全部对照|','|---|---:|---:|---:|---:|---:|---:|---|']
    for f in s['frames']:
        fmt=lambda x:'无可比分' if x is None else str(x)+'/4'
        doc.append('| '+' | '.join([('五水' if f['stage']=='discovery' else '六水')+'问法 '+str(f['frame']+1),*[fmt(f['hits'][a]) for a in 'ABC'],*map(fmt,f['empirical']),*map(fmt,f['oracle']),'是' if f['passed'] else '否'])+' |')
    doc+=['','|同条件比较|原答文字有变化|首 token 有变化|首 token 相同而全文有变化|输入长度差范围（token）|','|---|---:|---:|---:|---|']
    for comp,name in [('CA','固定数字，补全名称 C/A'),('BC','固定全名，省去数字 B/C'),('BD','无数字，补全名称 B/D'),('BA','同一实物的两种表示 B/A')]:
        vals=[c['comparisons'][comp] for c in s['cells']];delta=[v['token_delta'] for v in vals]
        doc.append(f"|{name}|{sum(v['raw_changed'] for v in vals)}/16|{sum(v['first_changed'] for v in vals)}/16|{sum(v['raw_changed'] and not v['first_changed'] for v in vals)}/16|{min(delta)} 至 {max(delta)}|")
    doc+=['','原答文字变化含标点及大小写。各条件实际词元及四处位置差见原题和结构化结果；首 token 有无变化与最终严格命中分别统计。','',
        '## 反例、解释及下一步','',interpretation,'','原生值按同题身份保存。四个位置均可查看输入嵌入、B20 MLP 写入前、写入量、写入后及 B39 块后残差。复算 56 个全词表首 token 和 B20 的 1,146,880 个坐标。24 条复用原场逐字节比对父档案的指定行。位置及名称长度可能不同。无 B39 单元门控或因果干预数据，维持原 24 个独立物对门。','',
        '[逐题 3D 原值](物品原值-3D.html) · [新旧原答与字段位置](case_results.jsonl)','','实物参照沿用已冻结的粉末规格。']
    for k,r in REF.items():doc.append('* '+r[0]+'。'+' · '.join(f'[参照 {i}]({u})' for i,u in enumerate(r[6],1)))
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
