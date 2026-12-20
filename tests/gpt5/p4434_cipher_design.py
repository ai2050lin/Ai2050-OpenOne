"""Word, label and role crossed in four-object re-encoding probes."""
from p4434_design import *
ARMS=['literal','replace','tag','reverse','lookup','symbol']
def records(t):
    rng=random.Random(443465);codes=list(itertools.permutations(C))
    cycle=[p for p in codes if all(a!=b for a,b in zip(C,p))]
    labels=list('ABCDEFGHJKLMNPQRSTUVWXYZ')
    for g in groups():
        i=g['cluster']
        if not g['fid'].endswith('-0'):continue
        words=[g['names'][0][0]+x+y for x,y in zip(rng.sample(labels,4),rng.sample(labels,4))]
        init=rng.sample(range(4),4);order=rng.sample(range(4),4)
        cipher=''.join(rng.choice(cycle));symbols=''.join(rng.sample(T,4))
        rules=rng.sample(range(4),4)
        for flip in range(2):
            show=order[flip:]+order[:flip]
            legend=rules[flip:]+rules[:flip]
            for a in ARMS:
                src=symbols if a=='reverse' else C
                dst=dict(literal=C,replace=cipher,tag=symbols,reverse=C,lookup=cipher,symbol=symbols)[a]
                unit='号' if a=='reverse' else '色'
                base=('标记表。'+'，'.join(f'「{src[j]}」{unit}记作「{dst[j]}」' for j in legend)+'。')
                if a not in ['lookup','symbol']:
                    base+='四只邮包。'+'，'.join(f'「{words[j]}」为「{src[init[j]]}」{unit}' for j in show)+'。'
                for j,key in enumerate(init):
                    query=(f'根据标记表，「{src[key]}」{unit}记作「' if a in ['lookup','symbol'] else f'根据标记表，邮包「{words[j]}」记作「')
                    text=base+query;ids,_=encode(t,text,C+T)
                    yield dict(fid=str(i),case_id=f'{i}-{flip}-{a}-{j}',cluster=i,split=g['split'],text=text,ids=ids,pos=[len(ids)-1],
                        arm=a,word=words[j],input=src[key],output=dst[key],letter=key,red_code=(T if a in ['tag','symbol'] else C).index(dst[0]),
                        gold=(T if a in ['tag','symbol'] else C).index(dst[key]),role=j,flip=flip)
def freeze(v):
    t=tok_for(MODELS['q14']);rows=list(records(t))
    assert len(rows)==5376 and len(set(r['word'] for r in rows))==448
    cfg=dict(stage='cipher',colors=C,tags=T,answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C+T],
             arms=ARMS,unit=611,layer=39,coord=4543,beta_red=0.016370550308442977,beta_weight=0.020837132944462315,
             budget='single Qwen3-14B <30min. Train selection on 16 discovery clusters before remaining endpoints')
    criteria=('112 independent initial-character clusters (16/32/64) x 4 packages x 2 paired orderings of facts and key x six tasks. '
      'Strict correct among four. Report all conditions; semantic interpretation of each arm requires discovery accuracy >=.8. '
      'Mask-free causal read at query end. Preregister 611 knockout and BF16 scores. On replace and lookup separately test frozen '
      'beta*z times red output basis against color named by the code for red, uniform and no-change baselines. '
      'Use prior beta and W projection for symbol transfer without fitting, separately examine identical-input identity and input-symbol reverse. '
      'Required for word-bias hypothesis: on both splits in both deranged arms, relative RMSE reduction >=50% vs code-for-red '
      'and paired lower 95% bound for MSE advantage positive. This is an output prediction, not proof of semantic or exclusive function. '
      'Compare 8 units matched by discovery log RMS, log norm and direction, fixed scalar, input gate/up scalar and subset, restoration, '
      'local FP32, KL, unique changes and ties. Select matching controls and upstream terms before non-discovery scoring, 3000 cluster samples. '
      '48 flat anchors >=.95 argmax agreement, max shift <=.75 across 8 candidates and relative error <.03, native replay and restore. '
      'No power guarantee on rare answer flips. Report nominal conditional changes, never extrapolate safety.')
    submit('q14_cipher'+v,'p4434_cipher.py',MODELS['q14'],rows,cfg,'换码后的末层输出竞争与原生参数干预',
       '打乱码表、对象次序与颜色。按第611单元和冻结投影预测清零分数，分别测试输入色、输出色、甲乙丙丁及真实权重。',
       '若主要改变输出红字，红色另编码时清零偏移仍指向红字。','输入颜色编码、答案先验、隐藏层尺度变化、格式和舍入。',
       criteria,'New package identifiers and mapping keys. Same character pool as the unrelated pilot, disjoint full strings.',
       dict(layers=[39,40],readouts=['query'],boundary='8 scores, native MLP pathway and logits, anchors, input and output weights'))
if __name__=='__main__':freeze(sys.argv[1])
