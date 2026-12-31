"""Descriptive evidence for specific token functions. Chosen after initial Qwen/GLM readout."""
from p4763_atlas import *
def describe_cases(k):
    d,doc,rows,fit,u=getset(k)
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'));f=dict(np.load(d/'scores.npz'))
    A=doc['arms'];off=A.index('off')
    def word(i):return [int(i),tk.decode([int(i)],skip_special_tokens=False)]
    labels=np.array([r['task']for r in rows]);ref=np.array(doc['ref'])
    def event(i):
        states={}
        for j,name in enumerate(A):
            states[name]=dict(top=word(f['ids'][i,j,0]),originalP=float(np.exp(f['lp'][i,j])),entropy=float(f['entropy'][i,j]))
        return dict(row=int(i),text=rows[i]['text'][k],ref=word(ref[i])if ref[i]>=0 else None,arms=states)
    res={}
    for b in tasks:
        ids=u[labels[u]==b]
        c={}
        for a in ['clean','off','ctrl','mean','shuffled']:
            j=A.index(a)
            # Structural counts without assigning semantic roles or post-hoc significance.
            common=collections.Counter(f['ids'][ids,j,0]).most_common(6)
            c[a]=dict(mostFrequent=[[word(t),int(n)]for t,n in common],originalP=float(np.exp(f['lp'][ids,j]).mean()))
        for name,mask in [('lost',(f['ids'][:,0,0]==ref)&(f['ids'][:,off,0]!=ref)),('gained',(f['ids'][:,0,0]!=ref)&(f['ids'][:,off,0]==ref))]:
            c[name]=[event(i)for i in ids[mask[ids]][:2]]
        if k=='llama':
            win=f['ids'][ids,:,0]
            c['article264']=dict(counts={s:int((win[:,A.index(s)]==264).sum()) for s in ['clean','off','ctrl','early','late']},
              toReference=int(((win[:,0]==264)&(win[:,off]==ref[ids])&(win[:,off]!=264)).sum()))
        res[b]=c
    res['lily']=[event(i)for i in [3278,3279]]
    return res
if __name__=='__main__':
    obj={k:describe_cases(k)for k in MODELS}
    write(R/'examples.json',obj)
    lines=['# 原词、反例和格式偏好 · P4763','','评分后补充的功能卡，不用于选择研究对象。只比较第一步，首选标点同样保留。参照为原文下一片或明确抄写的下一片。','']
    for k,report in obj.items():
        lines+=['## '+MODELS[k].name,'','|条件 | 高频原首选及行数 | 关群失去命中的首例 | 关群新增命中的首例 |','|---|---|---|---|']
        for a in tasks[:3]:
            t=report[a]
            names=', '.join([f'{tid} {w!r} ×{n}' for (tid,w),n in t['clean']['mostFrequent'][:3]])
            def fmt(c):
                if not c:return '无'
                r=c[0];x=r['arms']
                return f"行 {r['row']} · {r['text']} · {x['clean']['top'][1]!r} → {x['off']['top'][1]!r}".replace('|','&#124;')
            lines.append(f"| {titles[a]} | {names} | {fmt(t['lost'])} | {fmt(t['gained'])} |")
        lines+=['','同一百合标签的留出实例，事后按 Qwen 的补回结果选择。其他模型使用同一输入。','']
        for x in report['lily']:
            a=x['arms'];lines+=[f"- 行 {x['row']} · {x['text']} · 原首选 {a['clean']['top']}，关群后 {a['off']['top']}。"]
    lines+=['','## Llama 首选 264（空格加 a） · 事后核对','','| 条件 | 原样 | 关群 | 关匹配 | 关 B30 两个 | 关 B31 三十个 | 从 264 改对参考首片 |','|---|---:|---:|---:|---:|---:|---:|']
    for t0 in tasks:
        rec=obj['llama'][t0]['article264']
        lines.append('| '+titles[t0]+' | '+' | '.join(map(str,rec['counts'].values()))+' | '+(str(rec['toReference']) if t0 in [*tasks[:3],'hintCopy'] else '无')+' |')
    (R/'examples.md').write_text('\n'.join(lines)+'\n','utf8')
