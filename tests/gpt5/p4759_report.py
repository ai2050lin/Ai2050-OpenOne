"""Build the research atlas. CIs are resampled over families within each model."""
from p4759_score import *
def fmt(x):return '—'if x is None else f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]'
def table(title,cols,lines):
    return ['### '+title,'',' | '.join(cols.split()),' | '.join(['---']*len(cols.split())),*[' | '.join(map(str,row))for row in lines],'']
def main():
    review=read(R/'review.json')
    out=['# P4759 · 双词双景的高维交互图谱','','主验收为 32 个新四格家族 × 4 题，训练仅用旧词句式 A。方括号是按家族重采 2000 次的 95% 区间，未做多重校正。数值均按各模型自身坐标计算。','']
    summary={}
    for k in MODELS:
        v=read(R/f'{k}_scores.json');m=v['primary'];g=v['forecast']['14'];r=review[k]
        c=m['ci']
        pred=all(x[1]>0 for x in (g['angleGain'],g['vSingle'],g['four']['vsZero']))
        rescue=all(c[z][1]>0 for z in ('damage','rescue','vsSingle','vsRandom','vsShift'))
        v.update(natural=r,passes=dict(vector=pred,margin=rescue,meaning=r['passed']))
        v['explore']=read(R/'controls.json')[k]
        summary[k]=v
        out.extend(['## '+k,'',f"按预设标准，方向和误差 {pred}，分差修复 {rescue}，自然错义修复 {r['passed']}。",''])
        out+=table('场景两片、目标词与末位的同组跨句式优势','hs 场景一 场景二 词 末位 末位配对 末位错组 末位RMS',[[j,*[fmt(w['gap'])if w else '—'for w in a],fmt(a[-1]['same'])if a[-1]else '—',fmt(a[-1]['wrong'])if a[-1]else '—',f"{a[-1]['rms']:.4g}"if a[-1]else '—']for j,a in sorted(v['traces'].items(),key=lambda a:int(a[0]))])
        out+=['先在各句式提取四格交互，再比较同组 A/B 的方向余弦与 B 轮换一个家族的余弦。零向量无方向。场景先于词出现，因果掩码下不应带有后词的交互。','']
        out+=table('提前预测深层入口交互','hs 输入 方向余弦 幅度比 相对零降低SSE',[[j,b,fmt(a[b]['cos']),fmt(a[b]['ratio']),f"{100*a[b]['sseGain']:.2f}%"]for j,a in v['forecast'].items()for b in ('single','four','projected')])
        out+=['projected 先预测单句再按四格投影，测试同样需四条输入。hs14 四格相对单句余弦增量 '+fmt(g['angleGain'])+'，平方误差减少 '+fmt(g['vSingle'])+'，相对零写入减少 '+fmt(g['four']['vsZero'])+'。','']
        out+=table('完整释义竞争','干预 平均分差 相对损伤臂增量 正分/128 原正变负或零 原非正变正 受损后恢复 未损又受损',[[n,fmt(a['m']),fmt(a['gain']),a['win'],a['lost'],a['new'],a['restored'],a['harm']]for n,a in m['arms'].items()])
        out+=table('配对增量与对照稳健性','比较 主验收B 同句式A 去掉句号B 每片均分B',[[n,*[fmt(v[b]['ci'][n])for b in ('primary','frameA','content','norm')]]for n in c])
        out+=["damage 为原样减损伤，rescue 为四格补回减损伤，vs 项为等幅四格减各对照。coupling 为两次单独反转之和减原样与联合反转。unscaled 为使用预测自身幅度补回的增量。",f"原样四题均正 {m['allGood']}/32 族。B 去句号有 {v['changedDot']} 题改变原始判定，按片均分有 {v['changedMean']} 题改变。",'']
        out+=table('主分差分层','层 题数 跌出 恢复 平均补回',[[n,a['n'],a['lost'],a['restored'],a['gain']]for n,a in m['groups'].items()])
        out+=table('自由生成的条件隐藏判读','臂 S含同义 S中逐字匹配 W配对错义 G引导 U未决 O其他 字面改变 改写仍支持 恢复 原损伤臂非W转W',[[n,a['count'].get('S',0),a['exact'],*[a['count'].get(i,0)for i in 'WGUO'],a['change'],a['sameSense'],a['restored'],a['new']]for n,a in r['arms'].items()])
        out+=[f"原样支持变另一场景义 {r['n']} 题，涉及 {r['nf']} 族。下表列出这些样本及所有候选竞争失位。未判清的短续写不算错义。",'']
        out+=table('事后稳健性检验（不改主判据）','条件 族 题 领先 失位 分差损失 四格修复 四格比单句增量 四格方向余弦 四格减后投影余弦',[[key,a['families'],a['n'],a['win'],a['lost'],fmt(a['damage']),fmt(a['rescue']),fmt(a['vsSingle']),fmt(a['cosine']),fmt(a['fourVsProjected'])]for key,a in v['explore'].items()])
        out+=['equal 取题内所有等词元数的正反义配对分差平均，same_lengths 限正反两组长度分布相同，new_scenes 限两种场景都未在训练出现。各条件按有合格题的家族等权。','']
        texts=fragments(k);mar=diff(logits(k)[2])[:,test];q=prompts()
        ids=sorted(set(r['idx'])|set(np.where((mar[0]>0)&(mar[2]<=0))[0].tolist()))
        if ids:out+=table('反例与个案','ID 物词 场景 m原 m损 m四格 原文 反转后 四格后',[[T+test[i],q[T+test[i]]['word'],q[T+test[i]]['scene'],*[round(mar[z,i],3)for z in [0,2,6]],*[texts[z,i].replace('|','/')for z in [0,1,3]]]for i in ids])
    write(R/'conclusion.json',dict(phase=4759,models=summary,checks=read(R/'audit.json'),scope='local exploratory, no registry, no client changes'))
    (R/'atlas.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':main()
