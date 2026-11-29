"""Independent counts and human-readable counterexamples for the paired flag answers."""
from collections import Counter
from pathlib import Path
import json,sys
from flag_diagonal_reference import D,ROOT,rows,read,save
def run(w):
    s=read(w/'conclusion.json');plan=read(w/'protocol.json');items=rows(w/'case_results.jsonl')
    pairs=read(w/'paired-scores.json');qmap={q['case_id']:q for q in rows(w/'questions.jsonl')}
    assert len(qmap)==len(items)==s['prepared']
    received={r['case_id']:r for r in items if 'output' in r}
    assert len(received)==s['observed'] and sum(r['reused'] for r in received.values())==s['reused']
    report=['# 只给旗名，Qwen3-14B 能否分别答对同一面旗的两个角？','',
        f"共冻结 {s['prepared']} 个提问位置与问法组合。完成 {s['observed']} 道自由作答，其中 {s['reused']} 道复用同一模型快照、同题同 token 的旧结果，{s['new_model_inputs']} 道本次新测。剩余 {s['unopened']} 道按事先规则保留。模型只读英文名称和所问位置，原图与颜色参照只供评分。",'',
        '两份出版物在每个角的固定区域取得同一基本色。参照是指定图样或图样版本。回答须在 12 个 token 内以 EOS 结束，完整词匹配 11 个基本词；允许大小写、外部空白和 grey/gray。令上、下两题的实际回答为 w₁、w₂，各自参照为 c₁、c₂。单旗成绩 H = (1[w₁=c₁]+1[w₂=c₂])/2。把两个回答交换后再评分，可检查这一对回答里有没有位置特异的信息。只有两题同时正确，才算该旗的两个部位都答对。', '',
        '|轮次与问法|物品数|左上正确|右下正确|异色旗两角均对|同色旗两角均对|异色旗最小基线增益（99% 区间）|',
        '|---|---:|---:|---:|---:|---:|---|']
    examples={};checks={}
    for stage,res in s['gates'].items():
        for fr,g in enumerate(res['frames']):
            pool=[r for r in pairs if r['frame']==fr and f"{stage}/{r['code']}/{fr}/upper" in received];n=len(pool)
            assert n==g['flags'];ref=[];d=[];same=[];gain=[]
            for c in pool:
                qs=[received[f"{stage}/{c['code']}/{fr}/{k}"] for k in ('upper','lower')]
                pred=[q['word'] for q in qs];exp=[q['expected'] for q in qs];assert pred==c['answers'] and exp==c['expected']
                ref.append([u==v for u,v in zip(pred,exp)])
                (d if exp[0]!=exp[1] else same).append(all(ref[-1]))
                if exp[0]!=exp[1]:gain.append((sum(ref[-1])-sum(u==v for u,v in zip(pred[::-1],exp)))/2)
            assert sum(d)==g['both_different'] and len(d)==g['changed'] and sum(same)==g['both_same'] and len(same)==g['same'] and [sum(v[k] for v in ref) for k in (0,1)]==g['by_corner'] and abs(sum(gain)/len(gain)-g['gains']['swap_part'])<1e-8
            controls=', '.join(k for k,v in g['criteria'].items() if not v);checks[stage+'-'+str(fr)]=dict(failed=controls,wrong_binding=sum(r['answers']==r['expected'][::-1] for r in pool if r['changed']),same_answer_on_changed=sum(r['answers'][0]==r['answers'][1] for r in pool if r['changed']))
            h=g['ci99'];report.append(f"|{stage} / {fr+1}|{n}|{g['by_corner'][0]}|{g['by_corner'][1]}|{sum(d)}/{len(d)}|{sum(same)}/{len(same)}|{min(g['gains'].values()):+.1%}（{h[0]:+.1%} 至 {h[1]:+.1%}）|")
            for label,fn in [('异色两处均对',lambda r:r['changed'] and r['both']),('异色却给相同词',lambda r:r['changed'] and len(set(r['answers']))==1),('两处恰好答反',lambda r:r['changed'] and r['answers']==r['expected'][::-1]),('同色两处仍答错',lambda r:not r['changed'] and not r['both'])]:
                for r in sorted(pool,key=lambda c:c['code']):
                    if fn(r):
                        z=received[f"{stage}/{r['code']}/{fr}/lower"];examples.setdefault(label,(z['noun'],r['expected'],r['answers'],r['code'],fr));break
    report+=['','四种基线分别是对调同旗两处答案、其他设计家族的该部位众数、图样最近五旗的同部位众数、以及同问法下图样最近另一旗实际答词。区间在异色旗上按整个设计家族抽样，取四项增益最小值。少量家族和图案相似性限制推断；表内重复问法不增加独立物品数。','']
    for stage,g in s['gates'].items():
        for f in g['frames']:
            counts=checks[stage+'-'+str(f['frame'])];report.append(f"问法 {f['frame']+1}（{stage}）：互换角落造成的准确率差 {f['gains']['swap_part']:+.1%}，换成最相近另一面旗的答案后差 {f['gains']['swap_name']:+.1%}。异色旗中 {counts['same_answer_on_changed']} 面给了同词，{counts['wrong_binding']} 面把两个颜色恰好答反。未过项为 {counts['failed'] or '无'}。")
    for label,(obj,ref,pred,code,fr) in examples.items():
        report+=['',f"{label}：{obj}，第 {fr+1} 套问法，图样从左上到右下依次为 {' / '.join(ref)}，实际完整答词为 {' / '.join(str(x) for x in pred)}。[同题原值](双角-模型-3D.html#{code}-lower)"]
    for code in ('fr','it'):
        cm=[x for x in pairs if x['code']==code]
        if len(cm)==2 and cm[0]['answers']==cm[1]['answers']:
            report+=['',f"{received['discovery/'+code+'/0/lower']['noun']} 两种问法复现。同一旗面的两处依次为 {' / '.join(cm[0]['expected'])}，模型均答 {' / '.join(str(a) for a in cm[0]['answers'])}。"]
    report+=['','百分数相减表示百分点。近形另一旗的模型回答用于检验身份线索，其他旗的真实角落色众数用于检验图案先验。方位措辞、读图经验、旗面部件知识及颜色与位置的绑定都可能影响回答。skyblue 与 blue 的精确得分不同，保留实际字串以便审核。']
    report+=['','已运行题保留末位置 B39 整层 17,408 个门投影 G、值投影 U、乘积 A 以及前后残差。A = SiLU(G) × U；每个单元实际写入还要乘以下投影的相应列。本轮实验检验物品身份与部位的行为条件。单元原值可复查，各个单元是否造成一次答错或答对需要另有同题干预。']
    if not all(s['gates'].get(x,{}).get('passed',False) for x in ('discovery','confirm')):
        report+=['','完整双角行为没有在独立两阶段通过，未执行头与神经元阻断或原生恢复。旧绿灰 B39 组不能据此升级为旗帜部位知识电路。后续应优先区分“会说出组成色，却把两个位置答反”“同一面旗总报一个色”和“两个角分别答对”。一种新增验证是用一幅不含颜色提示、只标目标位置的坐标示意与纯文本位置描述对照；Qwen3-14B 为文本模型，若使用数字坐标或文本方位编码，要单独校准其位置理解。']
    report+=['',f"原模型运行 {s['run']}，快照 {plan['acquisition']['model_snapshot']}。浏览器核验过的原生数值与三维坐标见逐题回放。"]
    (w/'同一物品两个角如何选色.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    save(w/'paired-audit.json',dict(checks=checks,examples=examples,n=len(received)))
if __name__=='__main__':run(Path(sys.argv[1]).resolve(strict=True))
