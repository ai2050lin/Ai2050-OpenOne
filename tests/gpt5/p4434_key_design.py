"""Cross the original prefix key, rotated position and value in all attention layers."""
from p4434_restore_design import *
import p4434_restore_design as former
KARMS=['late','k0v0','k1v1','k0zero','zerov0','k0v1','k1v0','key0pos1','key1pos0','all0pos1','upper','lower']
def keyset(t):
    pilot=list(groups())
    previous=list(panel(t))
    rng=random.Random(44340944)
    for c in range(112):
        seen=pilot[3*c:3*c+3]+[previous[6*c]]
        root=seen[0]['names'][0][0]
        used=set(x for u in seen for x in u['names'])
        pool=[root+x for x in 'ABCDEFGHJKLMNPQRSTUVWXYZ' if root+x not in used]
        names=rng.sample(pool,3)
        g=dict(fid=f'{c:03}-4',cluster=c,split=seen[0]['split'],names=names,
            init=''.join(rng.sample(C,3)),order=rng.sample(range(3),3),output=[0,1,2])
        v=list(pack(t,g,1))
        for h in [0,21]:
            for r in v[h+6:h+9]:
                assert r['ids'][:2]==previous[0]['ids'][:2]
                r.update(case_id=g['fid']+r['op']+str(r['role']),arm='shared')
                yield r
def freeze(v):
    t=tok_for(MODELS['q14']);rows=list(keyset(t));assert len(rows)==672
    cfg=dict(stage='key',arms=KARMS,answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C],
             opening=[t.decode([j]) for j in rows[0]['ids'][:2]],budget='single GPU <30min')
    crit=('Follow-up after large single-position rescue. Fresh full labels, same format and 16/32/64 onset clusters. '
       'All post-record queries may access either no old key, key0 or key1. Restore all pre-command hidden states from the identical unedited '
       'prefix after each layer. Cross raw K and V projections at 0 and 1 before key normalization and rotation. '
       'Preserve K0 but zero its V, or zero K0 but preserve V0; swap V only, K only before RoPE or both before RoPE. '
       'Check effect of enabling key0 only in upper vs lower 20 blocks. Require full K0V0 >=.80 J6, late and K1V1 <=.1 in both splits. '
       'Key with zero value sufficiency requires >=.70 J6, gain over late and zero-K0 >=.5 with paired lower bound >0, '
       'and deficit from full K0V0 <=.10. Independent value contribution if full minus zero-value >=.20 with positive bound. '
       'Keep any ambiguous outcomes. 3000 paired cluster bootstraps. Report mean over heads of key attention at the first token of '
       'the second command and the query ends. 48 flat K0 mask checks (.95 winner agreement, .75 max drift, .03 norm); '
       'verify exact projection edits and prefix restoration. No assertion of first-token semantics or unique necessity.')
    submit('q14_key'+v,'p4434_key.py',MODELS['q14'],rows,cfg,'句首位置的键、值与旋转位置分离',
       '逐层只对第二条指令及之后开放旧前缀一个位置。交叉或清零 K 和 V 投影，后续层继续原生计算，保护早先的位置状态。',
       '若第一位置主要提供注意力分配而非内容，保留键清零值仍应恢复大部分整组表现。',
       '值携带内容、位置、早期上下文、注意力分布变化、非线性补偿和数值漂移。',crit,
       'New labels after seeing single-token control, no reuse of old example names, same scene class.',
       dict(layers='all',readouts=['next instruction','query'],boundary='native query heads and scores; key mass by layer and head'),
       [file_sha(Path(__file__)),file_sha(HERE/'p4434_relay_design.py'),file_sha(HERE/'p4434_restore_design.py')])
if __name__=='__main__':freeze(sys.argv[1])
