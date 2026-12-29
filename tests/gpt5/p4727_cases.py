from p4727_score import *
def cases(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows']
    x=np.load(d/'base.npy').astype(float);pairs=read(R/'pairs.json')
    objs=pairs[71]['pair']+read(R/'extra.json')
    ans=[]
    for i,(r,v) in enumerate(zip(rows[2000:],x[2000:])):
        k=i//8;y=v[:11];a,b=y.argsort()[-2:]
        ans.append(dict(name=r['name'],question=r['question'],expected=objs[k]['gold'][0][0]if k<4 else None,win=vocab[b],next=vocab[a],gap=y[b]-y[a],white=y[9],yellow=y[10],difference=y[9]-y[10],row=2000+i))
    correct=[sum(z['expected']==z['win']for z in ans[j:j+4])for j in range(0,32,4)]
    summary=dict(cases=ans,correct=correct,genus=[z['win']for z in ans[32:36]],blank=[z['win']for z in ans[36:]])
    print(tag,correct,summary['genus'],summary['blank'])
    win=native(x[:2000])[...,0,:11].argmax(-1)
    gold=np.array([[vocab.index(obj['gold'][0][0])for obj in pair['pair']]for pair in pairs])
    full=(win==gold[:,None])
    summary['both']=[full[:122].all(1).sum(),full[122:].all(1).sum()]
    summary['qualPairs']=np.flatnonzero(full.all((1,2)))
    # Case 71. Trace projected outcomes under both sources, both attributes, both names.
    a=np.load(d/'stages.npy').astype(float)
    tab=[]
    for j,level in enumerate(a):
        for f,alias in enumerate(['n','alias']):
            for side,u in enumerate(pairs[71]['pair']):
                for q in [0,1]:
                    for k,source in enumerate(names[:4]):
                        y=native(level)[1+4*k:5+4*k,71,f,side,q]
                        eff=center(((y[::2]-y[1::2])/2)[:,words])
                        tab.append(dict(stage=j,form=alias,name=u[alias],q=q,source=source,E2=sq(eff)[0],F2=sq(eff)[1],gain=gain(sq(eff)),white=y[:,9],yellow=y[:,10]))
    summary['trace']=tab
    write(d/'case71.json',summarize(summary))
    return full
if __name__=='__main__':
    sets=[cases(tag)for tag in sys.argv[1:]or MODELS]
    if len(sets)==3:
        shared=np.stack(sets).all((0,2))
        write(R/'eligibility.json',summarize(dict(bothAll=[shared[:122].sum(),shared[122:].sum()],pairs=np.flatnonzero(shared.all(1)))))
