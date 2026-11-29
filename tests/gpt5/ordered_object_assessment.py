"""Score every frozen read-direction contrast and verify emitted IDs and native arrays."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

from ordered_object_qwen import ARMS,TAG_WORDS,F,D,PARENT,read,rows,save,file_sha
from flag_band_sources import COLORS
from flag_band_model_audit import verify_native


def words(text,ended):
    if not ended:return []
    return ['gray' if w.strip().casefold()=='grey' else w.strip().casefold() for w in text.split(',')]


def assess(w):
    from transformers import AutoTokenizer
    result=read(w/'conclusion.json');plan=read(w/'protocol.json');setting=plan['analysis']['selection']
    assert result['state']=='completed' and file_sha(w/'questions.jsonl')==plan['dataset']['content_sha256']
    assert file_sha(PARENT/'case_results.jsonl')==setting['baseline']
    previous={r['case_id']:r for r in rows(PARENT/'case_results.jsonl') if 'output' in r}
    qs={q['case_id']:q for q in rows(w/'questions.jsonl')};ans={r['case_id']:r for r in rows(w/'case_results.jsonl')}
    assert len(qs)==len(ans)==result['measured']==result['prepared'] and ans.keys()==qs.keys()
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True)
    eos=read(Path(F.B.MODEL)/'generation_config.json')['eos_token_id']
    steps=verify_native(w,ans,setting['units'],tok,set(eos if isinstance(eos,list) else [eos]))
    grouped=defaultdict(dict);family={};original={};alignment=defaultdict(dict)
    for cid,q in qs.items():
        r=ans[cid];prior=previous[q['original_id']]
        assert r['expected']==q['expected'] and r['input']==q['prompt'] and q['physical_expected']==prior['expected']
        value=words(r['output'],r['eos']);assert value==r['words'] and r['correct']==(value==q['expected'].split(','))
        grouped[q['code'],q['frame'],q['source']][q['task']]=(value,q,r)
        original[q['code'],q['frame'],q['task']]=prior
        family[q['code']]=q['family_id']
        signature=dict(slot=q['card_tokens'],input=q['token_count'],owner=q['owner_tokens'],expected_ids=len(tok(q['expected'],add_special_tokens=False).input_ids))
        alignment[q['original_id']][q['source']]=signature
    all_matched=0;target_length_matches=0;tag_prompt_deltas=[];percode=defaultdict(list)
    for cid,g in alignment.items():
        def sig(arm):return [g[arm][k] for k in ('slot','input','owner')]
        match=sig('swapped')==sig('true')==sig('blank')
        assert match==qs['true/'+cid]['matched']
        all_matched+=int(match);target_length_matches+=int(g['true']['expected_ids']==g['swapped']['expected_ids'])
        tag_prompt_deltas.append(g['tags']['input']-g['true']['input'])
        percode[qs['true/'+cid]['code']].append(match)
    objects=[]
    for (code,fr,arm),tasks in list(grouped.items()):
        if arm!='true':continue
        grouped[code,fr,'no_card']={}
        for task,(v,q,r) in tasks.items():
            o=original[code,fr,task]
            grouped[code,fr,'no_card'][task]=(words(o['output'],o['eos']),q|dict(expected=o['expected'],source='no_card'),o)
    for (code,fr,arm),tasks in sorted(grouped.items()):
        fw,q,rf=tasks['forward'];bw,_,rb=tasks['reverse']
        physical=q['seq'];target=q['expected'].split(',');other=q['donor_expected'].split(',')
        n=len(physical);singles=[tasks[str(j)][0] for j in range(n)]
        pred=[t[0] if len(t)==1 else None for t in singles]
        assert target!=target[::-1] and all_matched==len(alignment)
        acceptable=set(TAG_WORDS if arm=='tags' else COLORS)
        valid_list=sum(len(v)==n and all(t in acceptable for t in v) for v in (fw,bw))
        changed=[j for j in range(n) if other[j]!=physical[j]]
        unchanged=[j for j in range(n) if other[j]==physical[j]]
        ord_first=[v==[target[0]] for v in singles]
        objects.append(dict(code=code,name=q['noun'],pair=q['pair'],family=family[code],frame=fr,arm=arm,seq=physical,
            target=target,other=other,forward=rf['output'],reverse=rb['output'],single=[tasks[str(j)][2]['output'] for j in range(n)],
            fw=fw==target,bw=bw==target[::-1],both=fw==target and bw==target[::-1],
            all_single=pred==target,positions=sum(a==b for a,b in zip(pred,target)),count=n,
            slot_hits=[a==b for a,b in zip(pred,target)],reverse_first_right=bool(bw) and bw[0]==target[-1],reverse_first_uses_head=bool(bw) and bw[0]==target[0],
            matched=all(percode[code]),valid_list=valid_list,valid_single=sum(t in acceptable for t in pred),
            composition=sum(Counter(v)==Counter(target) for v in (fw,bw)),repeat_answer=fw==bw and bool(fw),
            canonical_on_reverse=bw==target,repeat_first=all(ord_first),repeat_first_rate=sum(ord_first)/n,
            changed=len(changed),donor_hits=sum(pred[j]==other[j] for j in changed),
            real_hits=sum(pred[j]==physical[j] for j in changed),other_outputs=sum(pred[j] not in (physical[j],other[j]) for j in changed),
            unchanged_hits=sum(pred[j]==physical[j] for j in unchanged),unchanged=len(unchanged)))
    panel={};routes={};paired=[]
    for fr in (0,1):
        panel[fr]={}
        tab={a:{x['code']:x for x in objects if x['frame']==fr and x['arm']==a and x['matched']} for a in ('no_card',*ARMS)}
        for arm,bycode in tab.items():
            sub=list(bycode.values());summary={k:sum(r[k] for r in sub) for k in ('fw','bw','both','all_single','positions','count','composition','repeat_answer','canonical_on_reverse','repeat_first','valid_list','valid_single','changed','donor_hits','real_hits','other_outputs','unchanged','unchanged_hits')}
            summary['n']=len(sub);panel[fr][arm]=summary
            summary['slot_hits']=[sum(x['slot_hits'][j] for x in sub) for j in range(3)]
            summary['reverse_starts_right']=sum(x['reverse_first_right'] for x in sub)
            summary['reverse_starts_forward']=sum(x['reverse_first_uses_head'] for x in sub)
        for a,b in setting['groups']:
            sw=[tab['swapped'][x] for x in (a,b)]
            paired.append(dict(frame=fr,pair=a+'-'+b,donor_both_objects=all(r['donor_hits']==r['changed'] for r in sw),
                positions=sum(r['changed'] for r in sw),donor_hits=sum(r['donor_hits'] for r in sw)))
        def rate(arm,k):
            s=panel[fr][arm];return s[k]/s['n']
        src=panel[fr]['swapped']
        routes[fr]=dict(direction=all(rate(a,k)>=.6 for a in ('true','tags') for k in ('bw','all_single')) and all(rate('true',k)-rate(a,k)>=.25 for a in ('blank','no_card') for k in ('bw','all_single')),
            donor_position=src['donor_hits']>=.7*src['changed'],reciprocal_pairs=sum(t['donor_both_objects'] for t in paired if t['frame']==fr))
    data=dict(run=result['run'],snapshot=plan['acquisition']['model_snapshot'],old=setting['parent'],steps=steps,
        objects=objects,panel=panel,routes=routes,paired=paired,items=len(family),families=len(set(family.values())),
        matched_originals=all_matched,old_questions=len(alignment),target_length_matches=target_length_matches,
        tag_length_difference=sorted(Counter(tag_prompt_deltas).items()),unmeasured_head=True,
        tag_color_outputs=sum(r['eos'] and bool(r['words']) and all(v in COLORS for v in r['words']) for r in ans.values() if r['source']=='tags'),
        tag_outputs=sum(r['source']=='tags' for r in ans.values()))
    save(w/'cue-scores.json',data);return data


LABEL=dict(no_card='只给旗名（旧题）',true='真实色序',swapped='错配真实色序',blank='等长空白条目',tags='普通词标签')
def report(w,d):
    text=['# 直接给出次序，模型能按位置取词吗？','',
        f"本地 Qwen3-14B BF16 完整生成 {4*d['old_questions']} 个新回答，复用 {d['old_questions']} 个同一旗名、同一问法的自然回答。{d['items']} 面旗组成 5 对，覆盖 {d['families']} 个有旧题暴露的几何家族。每一对的条带方向、数目、组成色和每种颜色的重复次数一致，两个真实色序不同。两面旗都分别充当目标和资料提供方。整个研究只作题内诊断，先前未开封的 B 仍然封存。",'',
        '明示时插入图册色序，要求有值就按图册回答。正确卡和错配卡只交换条带色词。对照卡用相同位置的 blank 表示无记录。另一组把条带标成普通英文词并要求报标签，以检验反转和单位置取词。这个标签组修改了提问的属性词，其格式和语义都可能改变难度。错配题的按卡正确与现实正确分别计数。','',
        f"{d['matched_originals']}/{d['old_questions']} 个原问题在真实、错配和空白的卡槽 token 坐标、物名 token 坐标以及输入总长完全相同。真实卡与错配卡的期望答词 token 数一致 {d['target_length_matches']}/{d['old_questions']}。普通词标签相对真卡的输入 token 数差及频数为 {d['tag_length_difference']}。长度控制按实际分词器检验。",'',
        '|问法／条件|顺列正确|倒列正确|双向均对|各条单问均对|正确单个位置|组成词完全正确|单问各条全答成首项|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for fr in (0,1):
        for arm in ('no_card','blank','true','swapped','tags'):
            r=d['panel'][fr][arm];n=r['n']
            text.append(f"|{fr+1}／{LABEL[arm]}|{r['fw']}/{n}|{r['bw']}/{n}|{r['both']}/{n}|{r['all_single']}/{n}|{r['positions']}/{r['count']}|{r['composition']}/{2*n}|{r['repeat_first']}/{n}|")
    text+=['','倒列正确要求完整生成卡片序列的严格逆序并结束；空白和无卡按真实参照。单问全对要求三道独立问题各取对一条。两问法重复使用相同物品，五对足以诊断原题，但不足以确认跨家族中介。','',
        '|问法|只计真正调换的位置|跟错配卡|仍答图册真色|其他词或格式|交换来回都跟卡的物品对|未变位置仍答对|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for fr in (0,1):
        r=d['panel'][fr]['swapped']
        text.append(f"|{fr+1}|{r['changed']}|{r['donor_hits']}|{r['real_hits']}|{r['other_outputs']}|{d['routes'][fr]['reciprocal_pairs']}/5|{r['unchanged_hits']}/{r['unchanged']}|")
    text+=['','冻结的“明示后可按方向取词”门要求两问法分别在真卡和普通标签上倒列与各位置全对都至少 60%，真卡同时超过空白卡及无卡至少 25 个百分点。错配跟随门要求实际调换的位置至少 70% 选资料中的词。']
    for fr,v in d['routes'].items():
        text.append(f"问法 {fr+1}：方向与位置联合指标{'达到' if v['direction'] else '未达到'}诊断门，错配单位置跟随{'达到' if v['donor_position'] else '未达到'}诊断门。")
    def counts(arm,field):
        return '、'.join(str(d['panel'][j][arm][field]) for j in (0,1))
    text.extend(['',
        f"两种问法分别比较同一批十面旗。直接给真色序后，各条单问均对的旗从只给名称时的 {counts('no_card','all_single')} 面变为 {counts('true','all_single')} 面；加入等长空白资料时为 {counts('blank','all_single')} 面。真卡倒列正确 {counts('true','bw')} 面，换成一般词标签后倒列正确 {counts('tags','bw')} 面。方向改变和逐位置取词是两个可分别检验的输出要求。"])
    if all(v['donor_position'] for v in d['routes'].values()):
        text.append('真正换了内容的位置在两种问法都通过了逐位置跟卡率门。题面里的词及其排列足以在这些对象上系统性地改变选词。表中来回均跟随的配对数给出更严格的对象级边界。')
    else:
        text.append('错配后，严格逐位置跟随没有在两种问法共同达到预定值。即使模型能在真卡上报对某些位置，也不能用这些真卡样例断言它会按槽位读取被换入的资料。')
    if all(v['direction'] for v in d['routes'].values()):
        text.append('在这批已暴露的物品上，给出显式顺序在足够多的旗上救回了反向和单问，普通词标签也能取对。下一步可研究从名称到顺序的检索。')
    else:
        text.append('提供明示资料后，反向生成与各条位置的联合诊断门仍未在两种问法共同通过。当前结果只把瓶颈限定到实际失败的操作；不能把全部错误都归因于模型缺少旗色知识。')
    text.append(f"回查标签题的完整原话，{d['tag_color_outputs']}/{d['tag_outputs']} 个回答只含基本颜色词且正常结束。标签题沿用真实国旗和图册语境。第二种问法还让模型忽略条带上印的图案，接着询问印在条带上的标签，指令可能相互干扰；词表和提问措辞也跟着改变。该条件不能单独判断任意词序处理能力。")
    text+=['','把错误定位到具体位置。下表为描述性计数。每一格均为 10 面旗，末两列只检查倒列回答的第一个逗号分隔词。','',
        '|问法／条件|单问首条正确|单问中条正确|单问末条正确|倒列从正确末项开头|倒列仍从首项开头|','|---|---:|---:|---:|---:|---:|']
    for fr in (0,1):
        for arm in ('no_card','blank','true','swapped','tags'):
            r=d['panel'][fr][arm];cols=r['slot_hits']+[r['reverse_starts_right'],r['reverse_starts_forward']]
            text.append('|'+str(fr+1)+'／'+LABEL[arm]+'|'+'|'.join(map(str,cols))+'|')
    text+=['','## 同一旗帜的完整作答','',
        '|旗面／问法|条件|真实顺序|按本题顺序|顺问|倒问|各位置单问|','|---|---|---|---|---|---|---|']
    items=d['objects'];by={(r['code'],r['frame'],r['arm']):r for r in items}
    examples=[('ci',0)]
    alt=next(((r['code'],r['frame']) for r in items if r['arm']=='true' and (not r['bw'] or not r['all_single']) and r['code']!='ci'),None)
    if alt:examples.append(alt)
    alt=next(((r['code'],r['frame']) for r in items if r['arm']=='swapped' and r['donor_hits']<r['changed'] and all(r['code']!=c for c,_ in examples)),None)
    if alt:examples.append(alt)
    for c,fr in examples:
        for arm in ('no_card','blank','true','swapped','tags'):
            r=by[c,fr,arm];cells=[r['name']+'／'+str(fr+1),LABEL[arm],','.join(r['seq']),','.join(r['target']),r['forward'],r['reverse'],'、'.join(r['single'])]
            text.append('|'+'|'.join(x.replace('\n',' ↵ ').replace('|','｜') for x in cells)+'|')
    text+=['','## 定位范围和下一步','',
        f"逐个解码确认 {d['steps']:,} 个实际输出 token（含逗号、结束和截断记录）。每题首步 B39 全部 17,408 个单元的 G、U 和 SiLU(G)×U 均保存。与各步保存的 52 单元交集逐位复核，共 {4*d['old_questions']*52*3:,} 个首步 BF16 值相同。最后一层的值能回查这次作答，部位怎样进入上游头和末层单元仍需因果实验；本轮按家族门停止该项。",'',
        '下一项把“是否讲国旗”与“卡里的值是色词还是普通词”独立改变，统一问登记表格中的词，不要求想象印在旗上的文字。固定词数、槽位、答案格式，另测一次直接正向抄写，确认模型能输出这三个词，再分别测指向一个位置和倒序列举。只有在新材料上能预报并复现的行为，才值得进一步追踪资料位置和颜色选词的原生路径。对于无资料的物品知识，继续从已经通过范围内干预的绿灰组另查上游，明示跟卡实验不增加其因果物类数。','',
        f"运行 {d['run']}；无提示父运行 {d['old']}；快照 {d['snapshot']}。运行 ordered_object_qwen.py freeze / collect、ordered_object_assessment.py、flag_band_review.py、test_flag_band.cjs，全部自由作答和单元数据可复算。仅清理本次空缓存目录。",'',
        '[逐物原图、题面和按生成步的原生 3D](物品条带-3D.html)']
    (w/'直接给出位置次序时能否答对.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve(strict=True);report(folder,assess(folder))
