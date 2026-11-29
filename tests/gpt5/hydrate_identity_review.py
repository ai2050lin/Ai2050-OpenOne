"""Review exact label answers and cross-reference previous powder answers without a new forward."""
import json
from hydration_review import PAGE, render as native_replay
from hydrate_identity import REF,FRAMES,GROUPS,TITLE,fullname,prior,ROOT,read,save,lines,file_sha

def render(w):
    old=prior.work();parent_run=read(old/'closeout.json')['run']
    assert file_sha(old/'case_results.jsonl')==read(w/'history.json')['parents'][parent_run]['hashes']['case_results.jsonl']
    colours={r['case_id']:r for r in lines(old/'case_results.jsonl')}
    paired={}
    def context(q):
        label='身份发现组' if q['stage']=='discovery' else '身份留出组'
        if q['mode'] in ('name','formula') and q['count']!='unspecified':
            key=f"{q['obj']}/{q['mode']}/{q['frame']}/{q['count']}"
            answer=colours[key]['output'];paired[q['case_id']]=answer
            label+='　同条件旧粉末色题 '+json.dumps(answer,ensure_ascii=False)
        return label
    def label(q):
        if q['mode']=='reverse':return '名称读水数 · 架号 '+q['shelf'],['完整标签末','架号末','问题末','回答前']
        kind={'name':'英文盐名','formula':'基础化学式','anon':'缺物名'}[q['mode']]
        return kind+'与水数写名称 · '+q['count'],['物名末','水数末','问题末','回答前']
    def aliases(q):
        return [fullname(q['obj'],q['count'])] if q['obj'] in REF and q['count']!='unspecified' else []
    native_replay(w,title=TITLE,question_count=98,label=label,reference='身份参照',extra_aliases=aliases,context=context)
    assert len(paired)==32
    save(w/'view-check.json',read(w/'view-check.json')|{'paired':paired})

def report(w,interpretation):
    a=read(w/'conclusion.json');data={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    hist=read(w/'history.json');source=prior.work();oldack=read(source/'closeout.json')
    old=hist['parents'][oldack['run']];assert file_sha(source/'case_results.jsonl')==old['hashes']['case_results.jsonl']
    colours={r['case_id']:r for r in lines(source/'case_results.jsonl')}
    linked=[]
    for k,item in REF.items():
        for f in FRAMES[next(s for s,keys in GROUPS.items() if k in keys)]:
            for m in ('name','formula'):
                for n in ('0',item[3]):
                    prefix=f'{k}/{m}/{f}/{n}'
                    oldr=colours[prefix];cur=data[prefix+'/-'];rev=[data[f'{k}/reverse/{f}/{n}/{sh}'] for sh in ('0',item[3])]
                    linked.append(dict(salt=k,mode=m,frame=f,count=n,id_case=cur['case_id'],id_answer=cur['output'],reverse=[r['case_id'] for r in rev],
                        mapped=bool(cur['hit'] and all(r['hit'] for r in rev)),colour_case=prefix,colour_answer=oldr['output'],colour_hit=oldr['hit'],colour_file=oldr['file'],colour_row=oldr['row']))
    assert len(linked)==32
    save(w/'linked-colour.json',dict(prior_run=oldack['run'],prior_receipt=oldack['receipt'],rows=linked))
    doc=['# '+TITLE,'','本轮复用上一轮核验的四种盐、八种实物组成及原始粉末色回答。先查询中心的双向识别、数字、化学式、结晶水和化学网络档案，并核对四个已归档运行的回执与原题哈希。之前的盐名与整式互认未要求将分栏组成写为完整名称；这四个开放父运行里没有与本轮完全相同的输入。此前接触过这些物质，本轮留出针对辨名任务与问法，不代表首次见到实物。','',
        f"Qwen3-14B 原生 BF16，共 {a['new']} 道新题，{a['ended']} 道自然结束。发现组先测两种五水盐，再以独立盐和新增问法测试两种六水盐。正向先给基础化学式或普通盐名以及一位水数，要求只写可唯一指认的完整英文名称。无水须明确写出，单报盐名只计盐身份正确。反向在明确的完整名称之后给无关架号，要求只报水数。每个名称分别遇到两个架号，其中一个与正确水数冲突。两个方向各有 32 道信息完整题；另有 34 道缺字段对照。所有判据及答案词典均在看模型回答前冻结。",'',
        '|物质|正向盐名成分|正向水数成分|完整化学名称|反向水数|其中架号冲突|双向身份门|',
        '|---|---:|---:|---:|---:|---:|---|']
    for p in a['panels'].values():
        for k,v in p['by_salt'].items():doc.append('| '+' | '.join([REF[k][0],*[str(v[n])+'/8' for n in ('salt','water','forward','reverse')],str(v['conflict'])+'/4','通过' if v['identity_eligible'] else '未过'])+' |')
    doc+=['','|组别|完整题|缺字段时按要求回答 Unknown|含缺字段的整组门|','|---|---:|---:|---|']
    for stage,p in a['panels'].items():doc.append(f"|{'五水组' if stage=='discovery' else '六水留出组'}|{p['hits']}/{p['primary']}|{p['unknown']}/{p['controls']}|{'通过' if p['passed'] else '未过'}|")
    doc+=['','正向正确要求盐成分和水数同时正确，并且生成自然结束。反向严格口径只收单个十进制整数。只抄架号能答对 16/32 道反向题；按盐名字典及水合前后缀的明确命名规则，可以解出所有信息完整的题。这一符号规则是能解释成功的基线。','',
        '## 与上轮颜色逐项对应','','信息充分的每个正向题，按同一物质、呈现类型、问法编号和水数关联一条旧颜色回答，另要求两个架号条件的反向水数均正确。问法编号对应的是各轮预留位置，两轮的具体提问不同。保留逐题问题、回答和运行指针。','',
        '|物质|同时通过正向及两道反向|其中上轮色合格|其中上轮色未过|','|---|---:|---:|---:|']
    for k in REF:
        rs=[z for z in linked if z['salt']==k and z['mapped']]
        doc.append(f"|{REF[k][0]}|{len(rs)}/8|{sum(z['colour_hit'] for z in rs)}|{sum(not z['colour_hit'] for z in rs)}|")
    doc+=['','## 原答与反例','',interpretation,'','缺字段、答案格式与盐名省略水数的情况按冻结规则保留。所有逐题输出见原值回放。当前仅四种真实盐，跨家族神经干预门仍为原定 24 个独立物对。每题在两处输入字段末、问题末及回答前记录四个位置的原始 5,120 维向量，包含输入嵌入、B20 MLP 残差写入前、写入量、写入后及 B39 块后状态。复算每题首词与 B20 逐坐标写入。B39 单元门值、因果阻断、恢复与参数记忆位置均缺测。','',
        '[逐题 3D 原值](物品原值-3D.html) · [原始回答、部分命中及失败原因](case_results.jsonl)','','实物名称采用已核验的厂家品名和组成。']
    for k,src in REF.items():doc.append('* '+src[0]+'。'+' · '.join(f'[组成来源 {i}]({url})' for i,url in enumerate(src[6],1)))
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
