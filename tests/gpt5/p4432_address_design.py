"""Separate all-same-colour experiment with three unique names and counterbalanced movable tags."""
from p4432_design import *
def build(model):
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    def enc(x):return tok.encode(x,add_special_tokens=False).ids
    ci=[enc(c)[0] for c in C]
    bos=[2] if tok.token_to_id('<bos>')==2 else []
    rows=[];rng=random.Random(44323)
    import re
    for f in facts():
        if f['trial']>=3:continue
        old,new=f['init'][:2]
        tags=list('甲乙丙')
        rng.shuffle(tags)
        # Physical order and tag assignment are randomized independently. No true source labels in QK inputs.
        facts_text='三张图卡的底色如下。'+'，'.join('代号「'+tags[k]+'」图案「'+f['names'][k]+'」是「'+old+'」色' for k in f['order'])+'。'
        suffixes=[]
        for kind in ['name','tag']:
            for a,w in enumerate(f['names'] if kind=='name' else tags):
                suffixes.append((kind,a,'本次选中「'+w+'」。'))
        for i in range(3):
            q=question(f,i)
            suffixes.append(('query',i,q))
        for mode,a,s in suffixes:
            text=facts_text+s
            v=tok.encode(text,add_special_tokens=False)
            assert v.ids[:len(enc(facts_text))]==enc(facts_text) and tok.decode(v.ids)==text
            assert all(tok.decode(v.ids+[i])==text+c for c,i in zip(C,ci))
            def loc(end):
                return len(bos)+max(j for j,(u,w) in enumerate(v.offsets) if u<=end-1<w)
            matches=list(re.finditer('代号「([^」]+)」图案「([^」]+)」是「([^」]+)」色',facts_text))
            assert len(matches)==3
            # tag, picture, colour boundaries, always left to right in the text.
            pos=[loc(m.end(k)) for k in (1,2,3) for m in matches]
            word_end=re.search('「([^」]+)」',s).end(1)
            pos.extend([len(bos)+len(enc(facts_text))-1,loc(len(facts_text)+word_end),len(bos)+len(v.ids)-1])
            ids=bos+v.ids
            assert [ids[t] for t in pos[6:9]]==[ci[C.index(old)]]*3
            rows.append({**f,'case_id':f['family_id']+mode+str(a),'tags':tags,'cue':mode,'role':a,
                'text':text,'base':facts_text,'ids':ids,'pos':pos,'old':old,'new':new,'answer':old if mode=='query' else None})
    assert len(rows)==2592 and len(set(r['text'] for r in rows))==2592
    return rows,ci

def freeze_address(code,rev='1'):
    model=MODELS[code];prep.OUT=D
    check_write(D,4*2**30)
    snap=read(D/(model+'.json'))
    root,sid,report=getsource(code+'_cal1')
    rows,ci=build(model)
    title='三处同色的自动寻址、原生坐标写入和参数对照'
    crit=('Independent diagnostic. Discovery selector: pick highest accuracy prior-to-question QK score over three physical mentions, '
        'separately for name and tag. Search 2 taps x 3 source boundaries x all heads. Tie by layer/head/tap/source. '
        'Cue prefix separate from all three final questions. Precompute each possible write only once. '
        'For each edit role all three answers strict top1 among four; primary joint all nine. '
        'Same threshold as P4431: discovery all 3 raw baseline >=.80; compare fixed 1/4 native prototype automatic tag write to cyclic wrong address and same-size random on confirm and lock. '
        '3000 paired domain then triple resamples. Require positive 95% lower gain on both, and one-sided independent triple risk upper <=.05. '
        'Inadequate effective n for 5% even at zero errors; report descriptive bounds. Accuracy of name and tag selection separately. '
        'External literal lookup ceiling. Contrast frozen I-head KO, neighbour and rerouting; exploratory final MLP unit and scalar selected from discovery, matched scalar and bitwise reversal. '
        'No unique mediation claim. Causal versus trie anchor relative <.03, max four logits <=.75 and agreement >=.95.')
    cfg=dict(seed=4432,colors=C,color_ids=ci,stage='address',source=sid,head=report['frozen']['copy_head'],criteria=crit,
       exposure='Same nouns, new randomized slot tags, all same start. Three trials per triple. Previous tasks exposed.')
    prep.prepare(code+'_address'+rev,'p4432_address.py',model,dict(snapshot=snap,cases=rows,design=cfg),[],'P4432 '+model+' '+title,
       '同色三卡。只用点名单独前缀的注意力自动选位，原型改写后提问全部图案。标签和图案分开，按物理位置重排。',
       '固定原生头能够把代号对齐到对应颜色位置并令新物品的全部后续问题选择性改变。',
       '字符串匹配、标签位置、先验、顺序、因果读取时点、范数和并行计算路径。',crit,'card-address-v1',4432,
       dict(layers=list(range(35 if code=='gem' else 41)),readouts=['cue','colour','query_end'],boundary='raw BF16 and pre-query QK scores'),
       cfg['exposure'],'CUDA BF16 causal SDPA',dependencies=[file_sha(Path(__file__)),file_sha(HERE/'p4432_design.py')])
if __name__=='__main__':freeze_address(*sys.argv[1:])
