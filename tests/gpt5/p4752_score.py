"""Held-out downstream KL, semantic association margins and paired controls."""
from p4752_panel import *
import json
def ci(a):
    x=np.array(a,dtype=float)
    if not len(x):return None
    b=np.random.default_rng(4752).choice(x,size=(10000,len(x))).mean(1)
    return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
def score(tag):
    d=R/tag;doc=read(R/(tag+'.json'));rows=read(R/'rows.json')
    f=np.load(d/'output.npz');n=len(rows)
    y=f['logits'].astype(float);kl=f['kl'].astype(float);top=f['tokens'][:,:,0]
    assert kl.shape==(9,n) and np.isfinite(y).all()and np.isfinite(kl).all()and kl.min()>-.0001
    assert np.max(abs(kl[-1]))<.001
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    tokens={v:tok.decode([int(v)],skip_special_tokens=False)for v in np.unique(top)}
    def result(i):
        r=rows[i];c=r['candidates'];g=r['target']
        ans=dict(model=tag,row=i,prompt=r['text'],candidates=c,expected=None if g is None else c[g],
          raw=tag+'/output.npz',first=[tokens[v]for v in top[:,i]],KL=kl[:,i].tolist())
        if c:
            vals=y[:,i,[doc['words'].index(w)for w in c]]
            ans.update(cand_scores=vals.tolist(),winner=[c[j]for j in vals.argmax(1)])
        return ans
    cases=[result(i)for i in range(n)]
    with (R/(tag+'_cases.jsonl')).open('w',encoding='utf8')as out:
        for row in cases:out.write(json.dumps(row,ensure_ascii=False)+'\n')
    final={}
    ids=np.load(d/'units.npz')['ids']
    final['overlap']=[[len(set(a)&set(b))for b in ids]for a in ids]
    c=kl[:,:4096].reshape(9,32,16,2,4)
    # fit f=0 only, main endpoint hold f=1.
    for i,split in enumerate(['fit','hold']):
        for fr in range(2):
            x=c[:,:,8*i:8*(i+1),fr].mean(2).transpose(1,2,0)
            own=x[:,:,1:5].diagonal(axis1=1,axis2=2)
            other=(x[:,:,1:5].sum(2)-own)/3
            def compare(a):return [ci(a.mean(1))]+[ci(t)for t in a.T]
            out=dict(matrix=x.mean(0).tolist(),other=compare(own-other),active=compare(own-x[:,:,6]),equal=compare(own-x[:,:,7]))
            out['passed']=[min(p[1],q[1])>0 for p,q in zip(out['other'],out['equal'])]
            final[split+str(fr)]=out
            if i==1 and fr==1:
                final['perClass']=dict(zip([rows[128*j]['cl'] for j in range(32)],x.tolist()))
    idx=np.array([i for i,r in enumerate(rows)if r['task']==4 and r['split']=='hold'])
    m=np.array([np.array(cases[i]['cand_scores'])for i in idx]).reshape(-1,2,2,2,9,2)
    signed=(m[...,0]-m[...,1])*np.array([1,-1])[None,None,None,:,None]
    final['sense']={}
    for front in [0,1]:
        h=signed[:,1,front];ok=h>0
        cost=(h[:,:,0,None]-h).mean(1)
        out=dict(n=len(h),correct=ok.sum((0,1)).tolist(),both=ok.all(1).sum(0).tolist(),
           margins=h.mean((0,1)).tolist(),loss=cost.mean(0).tolist(),vsActive=ci(cost[:,5]-cost[:,6]),
           vsEqual=ci(cost[:,5]-cost[:,7]),vsOthers=ci(cost[:,5]-cost[:,1:5].mean(1)),
           bothCues=int((signed[:,:,front,:,0]>0).all((1,2)).sum()),kl=kl[:,idx.reshape(-1,2,2,2)[:,1,front]].mean((1,2)).tolist())
        final['sense'][str(front)]=out
    legacy={}
    for i,r in enumerate(rows):
        if r['split']!='legacy':continue
        slot=r['src']+'_'+str(r['f']);z=cases[i]
        cnt=legacy.setdefault(slot,[0,0,0])
        cnt[0]+=1;cnt[1]+=int(z['winner'][0]==z['expected']);cnt[2]+=int(z['first'][0].strip().casefold()==z['expected'])
    final['legacy']=legacy
    final['restoreTop']=int((top[0]==top[-1]).sum())
    write(R/(tag+'_scores.json'),final)
    print(tag,'KL',np.round(final['hold1']['other'][0],6),np.round(final['hold1']['equal'][0],6),final['hold1']['passed'])
    for k,u in final['sense'].items():print(k,u['correct'][0],u['both'][0],u['vsEqual'])
    return final
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:score(k)
