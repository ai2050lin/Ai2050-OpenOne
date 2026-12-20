"""Diagnostic only after opening ordered operations. All 24 colour permutations per domain."""
from p4431_design import *
from p4431_extra import transition
def generate():
    perms=list(itertools.permutations(C,3))
    for g,i,e,p,q in entities():
        parts=[p,q,'旁边的小方块']
        for o in range(2):
            init=''.join(perms[(i+12*o+5*g)%24])
            def describe(x):
                facts=[f'{part}涂成「{x[j]}」色' for j,part in enumerate(parts)]
                return f'图中的{e}，'+'，'.join(facts[::1-2*o])+'。'
            swaps={'S':f'互换{p}和{q}的颜色。','T':f'互换{q}和旁边的小方块的颜色。'}
            key=f's{g:02}{i:02}{o}'
            for arm in ['raw','number','reset']:
                codes=['SS','TT','ST','TS']
                if arm=='raw':codes=['','S','T']+codes
                for code in codes:
                    truth=transition(init,code,'')
                    base=describe(init)
                    if arm=='raw':ctx=base+''.join(swaps[t] for t in code)
                    elif arm=='number':
                        ctx=base+'按顺序执行以下两步。第一步，'+swaps[code[0]]+'第二步，'+swaps[code[1]]+'两步均已执行。'
                    else:
                        base=describe(transition(init,code[0],''))
                        ctx=base+swaps[code[1]]
                    for k,tgt in enumerate(parts):
                        yield dict(case_id=f'{key}-{arm}-{code or "I"}-{k}',family_id=key,e=e,g=g,i=i,
                          order=o,task='steps',arm=arm,program=code,role=k,parts=parts,init=init,split=split(g),
                          base=base,context=ctx,text=ctx+'现在'+tgt+'的颜色是「',answer=truth[k])
if __name__=='__main__':
    model=MODELS['q14']
    prep.OUT=D;check_write(D,2**30)
    cases=list(generate())
    assert len(cases)==12960==len({r['text'] for r in cases})
    for g in range(12):assert len({r['init'] for r in cases if r['g']==g})==24
    for r in cases:
        x=r['init']
        p=r['program']
        truth={'':'012','S':'102','T':'021','SS':'012','TT':'012','ST':'120','TS':'201'}[p]
        assert r['answer']==x[int(truth[r['role']])]
    ci=tokenize(model,cases)
    criteria=('Follow-up exploratory. Only Qwen3-14B had >=.80 discovery on each of I, S, T. '
        'Each domain covers every ordered triple of distinct colours once. Compare adjacent raw commands with numbered steps and external restart. '
        'Triple strict unique winners. Report overall and conditional on I,S,T. Joint on ST and TS as main, SS and TT separately. '
        'Paired counts by domain. No mechanism claim. Audit 48 flat probes: relative error <.03, max logit error <=.75, agreement >=.95.')
    cfg=dict(stage='steps',colors=C,color_ids=ci,method=criteria,seed=4431)
    prep.prepare('q14_steps1','p4431_steps.py',model,dict(snapshot=read(D/(model+'.json')),cases=cases,design=cfg),[],
       'P4431 Qwen3-14B 顺序重述与外部给定中间态的诊断',
       '同一初态和询问，连续命令、明确两步、外部代算第一步后重开单步，分开复核。',
       '若歧义是主因，明确步数与先后有望恢复；若外部重开效果更高，保留内部接续受限作为候选解释。',
       '提示长度、外部给定更多信息、直接降至单步、位置和词形。',criteria,'same-colour-role-update-v1',4431,
       dict(layers=[40],readouts=['query_end'],boundary='BF16 raw residual, four logits'),
       'Previously opened object domains and some raw commands. New colour grid and explicitly marked steps. Exploratory only.',
       'CUDA BF16 causal SDPA',dependencies=[file_sha(Path(__file__)),file_sha(HERE/'p4431_design.py'),file_sha(HERE/'p4431_extra.py')])
