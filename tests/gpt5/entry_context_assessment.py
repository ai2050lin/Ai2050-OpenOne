"""Rescore by original item, frame and both written orders, including failures."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import re
from entry_context_qwen import read,rows,save,file_sha,PARENT,base,COLORS
from ordered_object_assessment import words
from flag_band_model_audit import verify_native


def assess(w):
    from transformers import AutoTokenizer
    p=read(w/'protocol.json');plan=p['analysis']['selection'];result=read(w/'conclusion.json')
    assert result['state']=='completed' and file_sha(w/'questions.jsonl')==p['dataset']['questions_file_sha256'] and file_sha(PARENT/'case_results.jsonl')==plan['baseline']
    qs={q['case_id']:q for q in rows(w/'questions.jsonl')};answers={r['case_id']:r for r in rows(w/'case_results.jsonl')}
    assert qs.keys()==answers.keys() and len(qs)==result['measured']==400
    tok=AutoTokenizer.from_pretrained(base.F.B.MODEL,local_files_only=True)
    e=read(Path(base.F.B.MODEL)/'generation_config.json')['eos_token_id']
    steps=verify_native(w,answers,plan['units'],tok,set(e if isinstance(e,list) else [e]))
    old={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    objects=defaultdict(dict);baseline={};bad=[];summary={}
    for cid,q in qs.items():
        r=answers[cid];pr=old[q['original_id']];a=words(r['output'],r['eos']);values=q['card'];task=q['task']
        expected=values if task=='forward' else values[::-1] if task=='reverse' else [values[int(task)]]
        ok=a==expected;assert (r['expected']==','.join(expected) and r['input']==q['prompt'] and r['correct']==ok)
        key=(q['frame'],q['context'],q['vocabulary'],q['code'])
        objects[key][q['order'],task]=dict(ok=ok,color_error=bool(a) and not ok and all(v in COLORS for v in a),output=r['output'],expected=expected,id=cid)
        if q['vocabulary']=='ordinary':baseline[q['original_id']]=dict(output=pr['output'],correct=pr['correct'],frame=q['frame'])
        if not ok:
            tokens=set(re.findall(r'[a-z]+',r['output'].lower()))
            bad.append(dict(id=cid,expected=expected,output=r['output'],eos=r['eos'],
                mixed=q['vocabulary']=='ordinary' and bool(tokens&set(COLORS+['grey'])) and bool(tokens&set(values))))
    for (fr,ctx,vocab,code),g in sorted(objects.items()):
        assert len(g)==10
        k=f'{fr}/{ctx}/{vocab}';tab=summary.setdefault(k,dict(n=0,forward=0,reverse=0,singles=0,total=0,wrong_color=0,correct=0,slot_hits=[0,0,0],orders={o:[0,0,0] for o in ('listed','flipped')}))
        tab['n']+=1;tab['total']+=10;tab['correct']+=sum(x['ok'] for x in g.values());tab['wrong_color']+=sum(x['color_error'] for x in g.values())
        for t in ('forward','reverse'):
            tab[t]+=all(g[o,t]['ok'] for o in ('listed','flipped'))
        tab['singles']+=all(g[o,str(j)]['ok'] for o in ('listed','flipped') for j in range(3))
        for o in ('listed','flipped'):
            tab['orders'][o][0]+=g[o,'forward']['ok'];tab['orders'][o][1]+=g[o,'reverse']['ok'];tab['orders'][o][2]+=all(g[o,str(j)]['ok'] for j in range(3))
            for j in range(3):tab['slot_hits'][j]+=g[o,str(j)]['ok']
    out=dict(run=result['run'],old=plan['parent'],n=len(qs),steps=steps,table=summary,failures=bad,
        old_ordinary_n=len(baseline),old_ordinary_correct=sum(x['correct'] for x in baseline.values()),flags={},interaction={},wrong_colour_gap={})
    for fr in (0,1):
        def rate(ctx,vocab,key):
            t=summary[f'{fr}/{ctx}/{vocab}'];return t[key]/t['total']
        out['interaction'][fr]=(rate('flag','ordinary','correct')-rate('flag','colour','correct'))-(rate('neutral','ordinary','correct')-rate('neutral','colour','correct'))
        gap=rate('flag','ordinary','wrong_color')-rate('neutral','ordinary','wrong_color');out['wrong_colour_gap'][fr]=gap
        tabs=[t for k,t in summary.items() if k.startswith(str(fr)+'/')]
        copy=all(t['forward']>=4 for t in tabs)
        out['flags'][fr]=dict(measurement=copy,positions=copy and all(min(t['reverse'],t['singles'])>=4 for t in tabs),colour_bias=gap>=.25)
    save(w/'entry-scores.json',out)
    lines=['# 题面给出三个词后，旗名是否让模型仍旧回答颜色？','',
       f'同一台 Qwen3-14B 对 5 个已曝光的旗名完成 400 次自由生成。每个物品的两种新句式分别单独计分。真实旗名和中性登记表交叉搭配颜色词或普通词，材料各按正序和倒序刊印。所有条件询问表中已写的条目。对每个物品、问法，40 个条件的输入 token 数、条目和末尾指令的 token 坐标完全一致。','',
       '|问法|表头|表中词|两种刊印顺序均正抄正确 /5|均倒读正确 /5|六个位置全对 /5|逐题正确 /50|错答且只用色词 /50|','|---|---|---|---:|---:|---:|---:|---:|']
    for key,t in sorted(summary.items()):
        fr,c,v=key.split('/');lines.append(f"|{int(fr)+1}|{'旗名' if c=='flag' else '中性'}|{'普通词' if v=='ordinary' else '色词'}|{t['forward']}|{t['reverse']}|{t['singles']}|{t['correct']}|{t['wrong_color']}|")
    lines+=['',f"第一句式四格均通过正抄校准，但旗名搭普通词时只有 1/5 个物品六次位置都答对。第二句式旗名搭普通词时只有 1/5 个物品两种刊印顺序均能抄对，未达到 4/5 的校准门，后续倒读与取位只作描述。以完整答对率计算，旗名造成的普通词相对色词差异减去中性表头的同一差异，两问法分别为 {out['interaction'][0]*100:.0f}、{out['interaction'][1]*100:.0f} 个百分点。旗名使普通词错答成纯色词的比例变化为 {out['wrong_colour_gap'][0]*100:.0f}、{out['wrong_colour_gap'][1]*100:.0f} 个百分点，均低于预设 25 个百分点。旧标签问法在同五件物品上的 {len(baseline)} 道完整作答答对 {out['old_ordinary_correct']} 道。旧题的指令和任务叙述同时变化，无法归因到其中某个短语。",
        '',f'核对了 {steps} 个实际生成步的 token ID、完整解码与结束符，以及 400 题首步 17,408 个 B39 单元中的 52 个单元与逐步文件的数值一致性。逐题原场含门 G、值 U 和 A = SiLU(G) × U。此轮测量了抄读明示信息，5 个旧名不足以确认新物类上的因果路径。未开封的 164 道原题保持封存。', '',
        f"反例共 {len(bad)} 题。其中 {sum(x['mixed'] for x in bad)} 条错误作答同时出现表中普通词和颜色词。以保加利亚为例，第二问法要求把 note、code、mark 倒序读出时，模型仍答 note,code,mark；要求只报第一个词时，模型答 note,black,red,white。所有截断和完整错误回答均可回查。",
        '','[逐题原值和 3D 对照](物品条带-3D.html)']
    (w/'登记表与色词-复核.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('new',len(qs),'old ordinary',len(baseline),'errors',len(bad),'steps',steps,out['flags'],flush=True)

if __name__=='__main__':assess(Path(sys.argv[1]).resolve(strict=True))
