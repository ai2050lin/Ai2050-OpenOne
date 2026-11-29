"""Audit native arrays and provide the prespecified family- and alias-level contrasts."""
from pathlib import Path
import sys
from dual_name_qwen import evaluate, MATERIAL, read
from fresh_flower_review import PAGE, assess

def report(w,items,s,verified,steps):
    q=[r for r in items if r['answer'] is not None];m=read(MATERIAL/'conclusion.json')['domains']['flowers']['stages']
    outcomes={(r['taxon'],r['frame'],r['form']):r for r in q};assert len(q)==s['measured']
    gates=s['gates']['discovery']
    lines=['# 同一株植物换一个真实名称，Qwen 还会答对花色吗？','',
      f"本地 Qwen3-14B 在 {len(set(r['taxon'] for r in q))} 个新物种、{len(set(r['family'] for r in q))} 个植物科上完成 {len(q)} 道自由生成。每种有 USDA 全国俗名和映射到同一物种的另一个英文名。每科一株预定代表计入主结果，少数科内另测一株参照色不同的植物。每种的两名、每名的两种问法均测试。提示中没有给出色词或答案选项。", '',
      '|问法|独立科|主名答对|别名答对|两名均对|同答／其中同错|同科两物种四个名称全对|','|---|---:|---:|---:|---:|---:|---:|']
    for fr,t in gates.items():
        n=t['n'];lines.append(f"|{int(fr)+1}|{n}|{t['correct'][0]}/{n}|{t['correct'][1]}/{n}|{t['joint']}/{n}|{t['same']} / {t['same_wrong']}|{t['all_four']}/{t['within_pairs']}|")
    lines+=['','正确性要求自由回答为与参照相同的完整基本色词并自然结束。同答含两名字均答出同一个错误色的情况。把别名换成其他科、相同参照色的另一植物的别名，对照模型本就偏爱某种颜色而产生的表面一致。此交换限于有匹配项的代表物种，也可能存在难度差异。','',
      '|问法|同色对照数|真实两名同答|错配两名同答|两名均对减全局／科／属／拼写基线（百分点）|','|---|---:|---:|---:|---|']
    for fr,t in gates.items():
        scores='，'.join(f'{g*100:+.1f}（99% 单侧下界 {lo*100:+.1f}）' for g,lo in zip(t['gain'],t['lower99']))
        lines.append(f"|{int(fr)+1}|{t['swap_n']}|{t['own']}|{t['swapped']}|{scores}|")
    lines+=['','## 可检索原题','']
    examples=[(a,outcomes[n,fr,'alias']) for (n,fr,form),a in outcomes.items() if fr==0 and form=='primary']
    for label,condition in [('换名均对',lambda a,b:a['answer']==b['answer']==a['expected']),('换名均答同一错误色',lambda a,b:a['answer']==b['answer']!=a['expected']),('换名改变作答',lambda a,b:a['answer']!=b['answer'])]:
        pair=next(((a,b) for a,b in examples if condition(a,b)),None)
        if pair:
            a,b=pair;lines.append(f"- {label}。{a['taxon']} 的参照色为 {a['expected']}。{a['name']} 得到 {a['answer']!r}，{b['name']} 得到 {b['answer']!r}。题号 {a['id']}、{b['id']}。")
    t=gates['0'];lines+=['',f"代表物种中有 {t['disjoint_word_sets']}/{t['n']} 个的两个名字不共享完整英文词，有 {t['previous_families']} 个科曾出现在更早植物材料的记录范围内。题面排除了显式的十一种基本色词；false saffron 里的 saffron 仍可能提示黄色。保留这个正例和原评分，单列词义联想这一替代解释。这里的“新”指物种和检索到的题面。两词同答不保证两者都识别到了相同的实体。源库也可能复用植物学底本。", '',
      f"冻结行为门要求两问法各自在两个名称上均达到 70% 命中、至少 60% 两名同时正确、两种名的格式均达 90%，并且超过所有四种先验至少 10 个百分点，99% 按科重采样的单侧下界均为正。两问法实际是否通过为 {gates['0']['passed']}、{gates['1']['passed']}。保留材料只有 {m['confirm']['groups']} 个双名科，低于 12 科；四名同科异色对照只有 {m['confirm']['paired_groups']} 科。{s['unopened']} 题未执行。此次没有原生干预。", '',
      f"保留 {steps} 个真实生成 token ID 并逐题核对解码与结束位置。在物名末 token、物名后首 token、回答起点逐位核对 {verified} 个输入嵌入向量，末层回答位置的残差与生成记录逐位相同。三处均保存 41 个状态的 5,120 个残差坐标，回答起点另有 B39 原始 G、U 和门控乘积的 17,408 个单元。候选坐标仅供导航。", '',
      '该实验衡量模型能否跨两个名称稳定给出正确真实属性。范围内的同科异色四名对是更严格的补充。下一阶段需要另一个有明确实物参照、且能提供独立近类异色对的来源，先验收跨名称行为，再冻结上游来源与末层单元的因果预测。','',
      '[逐题三维与原值]('+PAGE+') · [全部真实回答及缺测原因](case_results.jsonl)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('核对',verified,'处原生嵌入、',steps,'个输出 token',flush=True)

if __name__=='__main__':assess(Path(sys.argv[1]).resolve(),evaluate,report)
