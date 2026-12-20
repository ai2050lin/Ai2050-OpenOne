"""Counterfactual factorial: same initial map, same future and question, different first command."""
from p4433_design import *
START='赵钱孙李周吴郑王冯陈蒋沈韩杨朱秦何吕张孔曹严华金魏陶姜谢邹苏马林'
LAST='宁帆柳安琳涛杰欣斌雨岩琪松梅恒洋泽铭然航辰玲哲文嘉瑶楠妍飞昕川婷浩远'
OPS=['I','S','T','SS','ST','TS','TT']
def move(init,op):
    state=list(init)
    for k in op:
        if k=='I':continue
        a,b=(0,1) if k=='S' else (1,2)
        state[a],state[b]=state[b],state[a]
    return ''.join(state)
def families(tokens):
    rng=random.Random(443317)
    assert len(START)==len(set(START))==32
    for i,last in enumerate(START):
        def common(name):
            return all(len(t.encode(name,add_special_tokens=False).ids)==2 for t in tokens)
        names=[last+s for s in LAST if common(last+s)]
        assert len(names)>=12,(last,len(names))
        rng.shuffle(names)
        colors=[''.join(p) for p in itertools.permutations(C,3)];rng.shuffle(colors)
        for j in range(4):
            values=names[3*j:3*j+3]
            order=list(range(3));rng.shuffle(order)
            for flip in range(2):
                yield dict(fid=f'{i:02}-{j}-{flip}',cluster=i,group=j,flip=flip,names=values,
                    init=colors[j],order=order if not flip else order[1:]+order[:1],
                    split='disc' if i<6 else 'confirm' if i<16 else 'lock')
def pack(t,f):
    names=f['names'];ix=f['order']
    base='三张图卡的底色如下。'+'，'.join('「'+names[r]+'」是「'+f['init'][r]+'」色' for r in ix)+'。'
    def cmd(k,s):
        p,q=(0,1) if k=='S' else (1,2)
        return '第'+s+'步，交换「'+names[p]+'」和「'+names[q]+'」'
    bos=int(t.token_to_id('<bos>')==2)
    def enc(x):return t.encode(x,add_special_tokens=False).ids
    for op in OPS:
        part=base+(cmd(op[0],'一') if op!='I' else '')
        first=part+('两张卡的底色。' if op!='I' else '')
        second=first+(cmd(op[1],'二')+'两张卡的底色。' if len(op)==2 else '')
        for role in range(3):
            text=second+'请查看三张图卡各自的底色。现在「'+names[role]+'」这张卡的底色是「'
            ids,idx=encode(t,text,C)
            def end(s):
                h=enc(s)
                assert ids[bos:bos+len(h)]==h
                return bos+len(h)-1
            loc=[idx(x.start(1)) for x in re.finditer('是「(.)」色',base)]
            p=[loc[ix.index(j)] for j in range(3)]
            assert [t.decode([ids[k]]) for k in p]==list(f['init'])
            yield {**f,'case_id':f['fid']+op+str(role),'text':text,'ids':ids,'role':role,'program':op,
                   'pos':p+[end(base),end(part),end(first),end(second),len(ids)-1],
                   'gold':C.index(move(f['init'],op)[role])}
def material(code):
    tokens={k:tok_for(v) for k,v in MODELS.items()}
    t=tokens[code]
    rows=[]
    for f in families(list(tokens.values())):
        z=list(pack(t,f))
        for a,b in [(3,6),(9,15),(12,18)]:
            for j in range(3):
                x,y=z[a+j],z[b+j]
                assert x['pos']==y['pos'],(x['text'],x['pos'],y['pos'])
                assert x['gold']!=y['gold']
                assert x['ids'][x['pos'][4]+1:]==y['ids'][y['pos'][4]+1:]
        rows+=z
    assert len(rows)==5376 and len(set(w for r in rows for w in r['names']))==384
    return rows,t
def freeze(code,v):
    rows,t=material(code)
    head=dict(q14=[28,21],gem=[23,3],glm=[23,10])[code]
    criteria=('Frozen 32 surname clusters x 4 nonoverlapping name triples x paired cyclic presentation. 6/10/16 clusters. '
     'Same first command alternatives S,T and identical future: stop, S or T. Unique top among four; report vocabulary tie-aware top1. '
     'Require original I,S,T all-three separately >=.80 on discovery, else diagnostic. Natural endpoint both orders J6 and all 12. '
     'At every layer all later tokens see both, only command through second name, only its identical trailing phrase, or neither. '
     'No first-step visibility should erase the conditional difference; verify max logit gap <=.75. '
     'Primary: with only the trailing phrase visible, correct six for both first choices at each fixed second, paired advantage vs none. '
     'Require >=.10 gain with positive lower 95% bound in both confirm and lock for each future, and stable under cyclic physical reorder. '
     'Secondary: mean contrast favoring the two mutually different true colors, free vocab hits, retained color sets and prior-head selection. '
     'Ridge on natural pre-question final state after step one vs before instruction. Predict future answer and actual four-way preferences by fixed query and next operation, normalized Gram plus 0.1I on discovery only. '
     'Report independent checks against single-step truth, last-only and empirical transition. 3000 paired surname resamples. '
     '48 flat anchors, relative state error <.03, max color drift <=.75 and >=.95 argmax agreement. If floor or drift, no mechanism confirmation.')
    cfg=dict(stage='transfer',colors=C,answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C],
       head=head,ops=OPS,arms=['both','names','tail','neither'],budget='single local CUDA GPU, <30 min each')
    submit(code+'_transfer'+v,'p4433_transfer.py',MODELS[code],rows,cfg,'第一步内容和尾句的因果可见性',
         '每对题固定初态、后继、提问和长度，只改变第一次交换。通过全层因果掩码控制后继可见的指令片段。',
         '如果公共尾句已足够承载中间态，后继只看尾句仍应可靠地区分第一次交换并完成整组。',
         '词面回溯、临时副本、掩码扰动、位置偏好和角色先验。',criteria,
         'All new full names. Same Chinese command family as P4432 plus inspect cue. Pilot and splits scored separately. No refitting.',
         dict(layers='all',readouts=['initial','first','second','query'],boundary='query 4 logits, full vocabulary winners, terminal states for ridge, fixed head, native trace examples'),
         [file_sha(Path(__file__))])
if __name__=='__main__':freeze(*sys.argv[1:])
