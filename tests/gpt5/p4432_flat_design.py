"""Post-discovery intervention. Freeze single step head, extend each readout with isolated leaf copies."""
from p4432_design import *
def chain(v):
    check_write(D,4*2**30)
    prep.OUT=D
    model=MODELS['q14'];stage='q14_chain'+v
    root,sid,src=getsource('q14_cal1')
    prev,rawid,other=getsource('q14_plain1')
    assert src['frozen']==other['frozen']
    assert min(src['frozen']['gate'][k] for k in 'ST')>=.80
    cases=[r for f in facts() for r in plain(f) if r['key'] in ('S','T','ST','TS')]
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    assert len(cases)==6912
    ci=tokenize(tok,cases)
    criteria=('Diagnostic intervention, data already opened. At sole head selected by single swaps S,T on discovery, '
        'change only the readout mix of three actual initial colour V vectors; preserve total attention on those sources in routing arms. '
        'Main: same-scenario single-query attention composition P_second @ P_first vs reversed, unchanged and uniform. '
        'Check also removal, matched neighbour, mute sources, hard true/false addressing. Explicit single-question side information; no independent replication. '
        'Report strict six-question successes, single swaps, full output KL, correct minus best alternative logit and 3000 paired cluster resamples. '
        'Require gain vs best of original, reverse, uniform with lower 95% bound above zero for both splits; single steps must be unchanged in composition. '
        'If only continuous margin changes, no recovery claim. Flat 48 anchors max four score drift <=.75, raw rel <.03 and >=.95 agreement. '
        'Check sham scores and recomposition relative <.035; halt for mismatch.')
    assert v=='2' and max(len(x['ids']) for x in cases)<=88
    check=read(D/'q14_chain1.questions.json')
    assert cases==check['cases']
    criteria+=' V1 numerical validation failed. Same data, arms, anchor indices and gates. No trie: native 48 x 88 flat batch plus independent native final-token continuations sharing original prefix KV only. Primary sham check unchanged. Compare to cached sham as well as original. V1 excluded.'
    cfg=dict(stage='chain',seed=4432,colors=C,color_ids=ci,head=src['frozen']['step_head'],sources=[sid,rawid],
        arms=['base','sham','compose','reverse','uniform','oracle','inverse','cut','neighbor','mute'],criteria=criteria)
    prep.prepare(stage,'p4432_flat.py',model,dict(snapshot=read(D/(model+'.json')),cases=cases,design=cfg),[],
      'P4432 v2 独立逐题前向 Qwen3-14B 单步注意力有序相乘与双步原生干预',
      '用同组两次单步的来源概率组成双步候选矩阵。保持三色总权重，改变问句末位一头，按原生 V/O 与下游重算。',
      '若单步能选对来源但双步接续出错，有序矩阵应比反序和均匀控制恢复更多六问正确。',
      '单步额外信息、顺序标注、真值注入、末端抄写、下游抵消、并行路径与数值漂移。',criteria,
      'card-state-composition-v1',4432,dict(layers=list(range(1,41)),readouts=['query_end'],
      boundary='Per-head source weights, all branch final residuals and four logits, full distribution KL'),
      'Previously exposed S/T/ST/TS families. New isolated end-position interventions. Global initial state gate not passed, diagnosis only.',
      'CUDA BF16 flat causal SDPA and native KV final token',dependencies=[file_sha(Path(__file__)),file_sha(HERE/'p4432_design.py')])
if __name__=='__main__':chain(sys.argv[1])
