"""Human-facing report, plus blinded-to-arm excerpts for descriptive reading of discordances."""
import hashlib
from collections import Counter
from b39_colour_continuation import D,R,FILES,TITLE,read,rows,save
from b39_continuation_review import PAGE,MAIN

def examples():
    cases=rows(D/'case_results.jsonl')
    chosen={}
    for case in cases:
        init=case['arms']['native/native']['branch']
        for key in MAIN:
            tested=case['arms'][key]['branch']
            if tested==init or tested is None or init is None:continue
            for branch in (init,tested):
                r=case['branches'][branch]
                code=hashlib.sha256((case['case_id']+'/'+branch).encode()).hexdigest()[:12]
                chosen[code]=dict(text=r['text'],ended=r['ended'],primary=r['score']['colour'],reason=r['score']['state'],case=case['case_id'],branch=branch)
    return chosen

def report():
    data=read(D/'conclusion.json'); v=read(D/'validation.json'); manual=read(D/'manual-review.json')
    c=data['counts'];pairs=data['matched_comparison'];ca=data['capture']
    cases=rows(D/'case_results.jsonl');by={r['case_id']:r for r in cases};discord=rows(D/'discordances.jsonl')
    codes=examples()
    assert set(codes)==set(manual['entries'])
    def row(arm):
        g=c[arm];n=g['matched'];return f"| {arm} | {sum(n.values())} | {sum(n.values())-n.get('identical_prefix',0)} | {n.get('changed_colour',0)} | {n.get('same_colour_timing',0)} | {n.get('same_colour',0)} | {n.get('unresolved',0)} | {len(g['changed_senses'])} |"
    scored=sum(data['natural_first_clause'].values());known=data['natural_first_clause'].get('affirmative',0)
    lines=['# 只在末层的第一步动手，整段回答会改报颜色吗？','',
           f"复用本地 Qwen3-14B 原生 BF16 的 39 个照片物义、两种无色词英文补全句（78 道）。首步对三个父运行逐臂复算，{v['verified']}/{v['arm_count']} 条已存作用的全词表首 ID 和十一色分数通过，最大分数误差 {v['max_saved_score_error']:.6g}，最大剂量偏差 {v['max_saved_dose_error']:.6g}。78 道的正常 B39 下投影输入、写前和写后原值逐坐标相同，同题原生恢复的全词表逐项相同。", '',
           '## 如何把改首词和改回答分开','',
           '模型只看原物名题面；照片参照留在评分端。首步的 B39（最后一块）MLP 写入发生在全部提示词的注意力键、值算出之后。如果改动只发生在这里，固定提示和第一个生成 ID 后，后续计算接收同一前缀。一道题中多个臂若有相同首 ID，只做一次后续自然前向。若换作 B29 的干预，更后层的缓存可不同，四个上游相关臂另存原首 ID 与缺续文原因。','',
           f"每条不同前缀复算至第一项 EOS 或第 32 个新 token。三份父档的 {v['arm_count']} 个末层记录归为 {data['branches']} 条不同的题目/首 ID 分支，{ca['ended']} 条遇到 EOS，{data['branches']-ca['ended']} 条到达长度上限。这是已暴露的同一组题。生成方式是原始文本续写，后面可能接解释、试题或另一段文字。首句与整段 EOS 判读分别记录。",'',
           '主要终点在看见实际续文前冻结。跳过开头的标点、引号和空白，在首个完结的句子或行中找肯定的单一基本色。多色、否定、未完句及未知句型保留原文和原因。完整 EOS 另沿用旧解析器；所问物体是否确为这个色，再用照片众数单独核对。观察到首句相同不保证未来整段不作补充。','',
           '## 匹配剂量的实测结果','',
           '| 父实验／首步操作（与同题原生相比） | 匹配题数 | 首 ID 改变 | 明确改报其他色 | 仍报同色但报色步数改变 | 仍报同色且步数相同 | 首词变但颜色未判定 | 首词变化涉及的物义 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in MAIN:lines.append(row(k))
    for k in ('overlap/shared','overlap/shared/rotate','overlap/green_only','overlap/gray_only','dose/shared','dose/shared/rotate','dose/green_only','dose/gray_only'):lines.append(row(k))
    lines+=['',f"直接逐题比较本色 32 单元抑制与其同位等幅旋转，符合剂量的 {sum(pairs.values())} 道中，{pairs.get('identical_prefix',0)} 道首 ID 相同，{pairs.get('changed_colour',0)} 道首句肯定了不同的色词，{pairs.get('same_colour_timing',0)} 道报同色但时点移动，{pairs.get('same_colour',0)} 道报同色且时点相同，另有 {pairs.get('unresolved',0)} 道首词不同但两端无法都判为明确色。就这批有限题而言，使两臂明确答案色不同的数目下界与把未定都算作变化的上界为 {data['direct_bounds']}，它不是总体置信区间。首词不同涉及 {len(data['direct_changed_senses'])} 个不同物义。共用首词支路的确定性一致只计一次。",'',
           f"原生组 78 段中，首句可判 {known}/{scored}，其中 {data['natural_agrees_photo_mode']} 与相应外部照片多数色一致。全部不同续文分支的首句结果 {dict(data['branches_by_state'])}；要求 EOS 的整段严格口径为 {dict(data['strict_eos'])}。是否出现某个颜色词和它是否回答这件物体是两个字段。",'',
           '## 逐题反例与可直接检索的原答','']
    main=read(D/'paired-arms.json')['native/unit vs native/unit_ctrl']
    probability=main['paired_incidence_difference_bounds']
    lines[-2:-2]=[f"同一物义两问法先求平均、每个物义等权，以各操作相对于同题原生的改色率作差。主比较覆盖 {main['n_senses']} 个物义，肯定改色率（本色抑制减旋转）的有限面板界限为 {100*probability[0]:.2f} 至 {100*probability[1]:.2f} 个百分点。每个未定回答同时保留可能界限，同首词的相同续文消去。各父实验全部预定成对对照的逐物义分项保存在 paired-arms.json。",'']
    for noun in ('hill','gravel'):
        for r in cases:
            if r['noun']!=noun:continue
            vals=[]
            for name in ('native/native','native/unit','native/unit_ctrl'):
                arm=r['arms'][name];b=r['branches'].get(arm['branch'])
                if not b:vals.append(name+' 无');continue
                vals.append(name+' '+repr(b['text'])+'（首句 '+(b['score']['colour'] or b['score']['state'])+'，'+('EOS' if b['ended'] else '截断')+'）')
            lines.append('- '+r['case_id']+'　'+'；'.join(vals))
    lines+=['',f"另附 {len(discord)} 条主要干预或配套对照中首词相异的逐臂记录，以及 {len(codes)} 条去掉干预名后逐段阅读的续文。阅读摘记作为解释，保留冻结的自动判读和两者分歧。",'',manual['summary'],'','## 解释与下一步','',manual['next'],'',
            '后验所得的局部因果解释只适用于这些逐行对应的操作、该固定快照和这两句英文。物名的先验、真实物体的具体身份属性和上游来源没有在本轮作新的干预。查重回执、原剂量、未过匹配门的题和未能唯一判读的续文均可复核。','',
            '[逐题与全部干预](case_results.jsonl) · [逐 token 与原生单元 3D]('+PAGE+')']
    (D/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    import sys
    if sys.argv[1]=='read':
        for code,r in sorted(examples().items()):
            print(code,repr(r['text']),r['ended'])
    else:report()
