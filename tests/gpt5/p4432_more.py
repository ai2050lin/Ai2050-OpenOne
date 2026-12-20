"""Frozen extension protocols. All parents must have a verified server receipt."""
from p4432_design import *
def parents(code,cfg):
    cases={};info=[]
    for stage in ['cal','plain']:
        root,sid,report=getsource(code+'_'+stage+'1')
        if info:assert report['frozen']==cfg['frozen']
        info.append(sid);cfg.update(frozen=report['frozen'])
        with (root/'case_results.jsonl').open(encoding='utf8') as f:
            for line in f:
                x=json.loads(line);cases[x['case_id']]=x
    cfg['sources']=info
    return cases
def note_rows(f,answers):
    base=first(f);fid=f['family_id']
    def replies(key):
        return ''.join(C[v] if v>=0 else '空' for v in [answers[fid+'-'+key+str(j)]['pred'] for j in range(3)])
    for code in ['ST','TS']:
        stage1,stage2=commands(f,code)
        prefix=base+stage1
        actual=move(f['init'],code[0])
        wrong=actual[1:]+actual[:1] if (f['trial']+f['j'])%2 else actual[2:]+actual[:2]
        correct=move(actual,code[1])
        own=replies(code[0])
        for label,mark in [('right',actual),('wrong',wrong),('stale',f['init']),('blank','空空空'),('own',own)]:
            note='此时记录为，'+desc(f,mark)
            ctx=prefix+note+stage2
            for r in requested(f,code+label,code,ctx,base,prefix):
                r.update(arm=label,note=note,mark=mark,implied=move(mark,code[1])[r['role']],
                      prior=[replies(k) for k in ['I','S','T',code]])
                assert r['answer']==correct[r['role']]
                yield r
def spec(code,stage,cfg,tok):
    parents0=parents(code,cfg)
    if stage=='note':
        rows=[r for f in facts() for r in note_rows(f,parents0)]
        cfg['color_ids']=tokenize(tok,rows,True)
        for j in range(0,len(rows),15):
            for r in rows[j:j+15]:
                ref=rows[j+r['role']]
                assert r['pos']==ref['pos'] and r['midpos']==ref['midpos']
                diff={i for i,(x,y) in enumerate(zip(r['ids'],ref['ids'],strict=True)) if x!=y}
                assert diff.issubset(r['midpos'])
                if r['arm']=='wrong':assert len(diff)==3 and r['answer']!=r['implied']
        # Additional calibration, no change to the original I/S/T gate. No note is read in these rows.
        neutral=[]
        for f in facts():
            for k,cmd0 in [('noop','第一步，三张图卡的底色都保持原样。'),('notice','第一步，请查看三张图卡各自的底色。')]:
                base=first(f)
                for r in requested(f,k,'',base+cmd0,base,base):
                    r['arm']=k
                    neutral.append(r)
        assert tokenize(tok,neutral)==cfg['color_ids']
        for r in neutral:r['midpos']=r['pos'][:3]
        rows+=neutral
        return rows,'等长中间记录、旧态和模型自行读出','p4432_note.py',(
            'Every token identical except three colour tokens. Same two commands. Strict all six for both orders. '
            'Primary: correct record minus max(blank, stale, wrong). 3000 hierarchical paired resamples of domains and then triples. '
            'Require discovery primitive gate, lower bound >0 separately in confirm and lock, and at least 10pp absolute gain over each. '
            'Other metrics exploratory. Keep and inspect commands without a swap as separate no-op checks. Own first-step forced answers are reinserted by external code, not free generation. Ties masked. '
            'Read original and intermediate sources with the same discovery head. Learned soft transition only on discovery. '
            '48 flat anchors at least .95 winner agreement, relative norm error <.03, max four logit difference <=.75.'),\
            'New equal-length prompts. Known domains and command pairs. No claim of independent replication of selected mechanism.',\
            '两步间加入格式固定的记录，控制前后缀和长度，逐个核对只有三个色词可变化。模型自行读出只用单步结果。',\
            '若能使用中间记录，正确记录比错位、初态与无信息记录提升双向联合正确率，且错误记录会系统改变所选颜色。',\
            'BF16 final state and paired attention log probabilities for six locations at fixed heads.'
    if stage=='address':
        from p4432_address_design import make
        return make(cfg,tok,parents0)
    raise ValueError(stage)
