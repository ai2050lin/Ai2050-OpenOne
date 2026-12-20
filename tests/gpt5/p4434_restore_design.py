"""Dissociate early context dependence, token anchors and head-level rescue on new full names."""
from p4434_relay_design import *
ARMS=['full','late','early','token0','token1','period','noop','qk','vo','head','control','reverse']
def panel(t):
    prior=list(groups());rng=random.Random(443498)
    for c in range(112):
        dev=prior[3*c:3*c+3]
        root=dev[0]['names'][0][0]
        used=set(x for u in dev for x in u['names'])
        names=rng.sample([root+x for x in 'ABCDEFGHJKLMNPQRSTUVWXYZ' if root+x not in used],3)
        init=''.join(rng.sample(C,3))
        g=dict(fid=f'{c:03}-3',cluster=c,split=dev[0]['split'],names=names,
            init=init,order=rng.sample(range(3),3),output=[0,1,2])
        v=list(pack(t,g,1))
        for h in [0,21]:
            for r in v[h+6:h+9]:
                opening=t.encode('每人手里有一个彩球。「',add_special_tokens=False).ids
                assert opening==r['ids'][:len(opening)] and len(opening)>3
                r.update(stop=len(opening)-1,case_id=g['fid']+r['op']+str(r['role']),arm='shared')
                yield r
def freeze(v):
    t=tok_for(MODELS['q14']);rows=list(panel(t))
    assert len(rows)==672 and len(set(x for g in rows for x in g['names']))==336
    cfg=dict(stage='restore',arms=ARMS,head=[28,21],control=22,budget='single Qwen3-14B <30min',
        opening=[t.decode([k]) for k in rows[0]['ids'][:rows[0]['stop']+1]],
        answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C])
    crit=('Motivated by P4434 relay and permutation diagnostics. New full names not used in pilot, same 112 onset clusters and same sentence. '
       'Natural text includes explicit correct first state. Late mask hides preceding history only after this state; early does so before the record. '
       'Check late retains first state in >=.8 of orders and early J6 >=.5 in both later splits. '
       'Test whether allowing one noninformative initial key (position 0) after late cut recovers J6 >=.20 vs late and >=.10 vs both alternative '
       'same-size noninformative keys (position 1 or intro period), with positive paired lower bounds in both later splits. '
       'Head 28/21 rescue at final query: early donor to late target has identical allowed key positions. Compare substitution of QK attention '
       'probabilities, V alone, entire head, neighbor 22, and reverse ablation. Require J6 advantage >=.10 over late and neighbor with lower bound >0 '
       'for full head, and reverse loss >=.10 with positive lower bound; test QK and V separately vs same sham. 3000 paired cluster resamples. '
       'No claim of uniqueness, attention-sink identification or natural automatic composition. 48 flat full anchors, relative error <.03, '
       'winner agreement >=.95 and maximum 4 score drift <=.75. Mixed-head reconstructions require relative error <.03, sham vs late agreement >=.95 '
       'and maximum drift <=.75. Separate calibration from interventions.')
    submit('q14_restore'+v,'p4434_restore.py',MODELS['q14'],rows,cfg,'晚遮挡的无信息词元对照及注意力头救援',
        '新对象和初色，固定完整中间状态。分别恢复一个没有颜色信息的前缀词元，或在同一后继可见域替换原生头输出。',
        '晚遮挡后的停步可能来自通用的前缀可见性，或可由固定头的选位和写入局部逆转。','源 token 身份、位置、归一化、掩码引入的分布漂移、并行计算与多头补偿。',
        crit,'Same format, new labels and triples, onset clusters repeated. Motivated by exposed findings. 16/32/64 clusters.',
        dict(layers='all',readouts=['end of query','pre-o-projection'],boundary='native BF16 query heads and attention weights, raw scores and anchors'),
        [file_sha(Path(__file__)),file_sha(HERE/'p4434_relay_design.py')])
if __name__=='__main__':freeze(sys.argv[1])
