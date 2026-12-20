"""New third triple from every cluster. Score actual text and explicit sequential alternatives."""
from p4434_relay_design import *
KINDS=['I','S','T','stateS','stateT']
FORM=['compact','separated','named']
def serial(t,fr):
    assert fr==1
    def enc(s):
        a=t.encode(s,add_special_tokens=False).ids
        assert t.decode(a)==s
        return a
    for g in groups():
        if not g['fid'].endswith('-2'):continue
        x=g['init'];base,cmd,ask=parts(g,fr)
        for k in KINDS:
            op=k[-1];y=move(x,op);ix=g['output']
            ctx=base+('' if k=='I' else cmd(op))
            if k.startswith('state'):ctx+='以下是最新情况。'+parts(g,fr,y)[0]
            names='、'.join('「'+g['names'][j]+'」' for j in ix)
            for a in FORM:
                if a=='named':
                    prefix=ctx+'现在，'
                    def answer(u):return '，'.join('「'+g['names'][j]+'」拿着「'+u[j]+'」球' for j in ix)+'。'
                else:
                    prefix=ctx+'按'+names+'的顺序'+('连写三个颜色字，不加标点' if a=='compact' else '写三个颜色字，用顿号隔开')+'。答案是「'
                    def answer(u):return ('' if a=='compact' else '、').join(u[j] for j in ix)+'」'
                def path(u):
                    ans=answer(u);tokens=enc(ans)
                    assert t.decode(enc(prefix)+tokens)==prefix+ans
                    return dict(text=ans,tokens=tokens)
                yield dict(**g,op=k,form=a,case_id=g['fid']+'-'+k+'-'+a,text=prefix,ids=enc(prefix),
                           truth=path(y),stale=path(x),one=[enc(ctx+ask(j)) for j in ix],target=''.join(y[j] for j in ix))
def freeze(v):
    fr,parent=frompilot('q14','run-gltx16ro')
    t=tok_for(MODELS['q14']);rows=list(serial(t,fr))
    assert len(rows)==1680
    cfg=dict(stage='serial',parent=parent,answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C],
        conditions=KINDS,forms=FORM,budget='one GPU <=45min',limit=7,stop='」')
    crit=('Third triple in each of 112 clusters; 16 discovery previously used for initial calibration; 32 confirmation and 64 lock new full identifiers. '
      'I, S, T and S/T followed by explicit new facts. For each, randomly requested name order independently of initial fact order. '
      'Compare isolated single queries, compact and separated unrestricted greedy continuations through closing quote or 7 generated tokens, '
      'and teacher-forced full log P of canonical correct and initial strings including punctuation. Named outputs are sequence likelihood and conditional '
      'color slot probes with supplied scaffold and correct prior colors only. Do not treat as free generation. '
      'Record greedy prefix accuracy separately from quote-complete exact text, bad format and tie decisions; do not drop failures. '
      'Primary: strict joint isolated accuracy minus compact greedy correct prefix >=.30 with paired lower 95 percent bound >0 on both later splits '
      'across S and T, and isolated I/S/T each >=.8. Additional diagnostic: is first incorrect color already sensitive to operation, '
      'and does explicit updated text or separator resolve the gap? 3000 paired onset resamples. 48 flat prefill anchors >=.95 argmax agreement, '
      'max drift <=.75 relative <.03. First exact mismatch in candidate paths uses unconstrained full-vocabulary greedy decoding to continue; '
      'always use previous emitted IDs. No chat wrapper or additional training.')
    tag='q14_serial'+v;assert not (D/(tag+'.plan.json')).exists()
    submit(tag,'p4434_serial.py',MODELS['q14'],rows,cfg,'逐名读取与连续表达的同题比较',
        '随机打乱信息排列和输出顺序，区分原始状态、真正交换和明示新状态。逐词元测完整答案概率，直接生成两种格式。',
        '即使通过单步逐问门槛，连续写三个颜色仍可能复述旧状态。','格式错、答案分词、已有记录干扰、读出提示与查询顺序。',
        crit,'One third triple per cluster, separated from relay; development names seen only in pilot. No label-based format selection.',
        dict(layers='all',readouts=['answer start','generated','color slots'],boundary='full answer log probabilities, IDs, forecasts, BF16 anchors'),
        [file_sha(Path(__file__)),file_sha(HERE/'p4434_relay_design.py')])
    path=D/(tag+'.plan.json');p=read(path)
    p['acquisition']['generation'].update(new_tokens=7,method='greedy until closing quote or seven tokens, compact and separated only')
    prep.validate_plan(p);save(path,p)
if __name__=='__main__':freeze(sys.argv[1])
