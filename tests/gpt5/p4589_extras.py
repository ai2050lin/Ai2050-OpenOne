from p4589_score import *
def extras(d):
    validate(d)
    z=np.load(d/'scores.npz');y=z['full'].reshape(len(test),2,2,-1);hit=(y.argmax(-1)==label[:,None,None]).all((1,2))
    top=np.load(D/'effects.npz')
    rows0=[];catalogue={}
    for i,c,w in zip(E,C,W):
        js=np.where((gen9==gen9[i])&(label==ref[i]))[0]
        votes=y[js].argmax(-1)
        u,v=label[i],ref[i]
        margins=y[js,:,:,u]-y[js,:,:,v];gap=y[i,:,:,u]-y[i,:,:,v]-margins.mean(0)
        a=test[i];counts=a['hist'];nv=int(counts[str(v)])-1;k=sum(counts.values())-1
        row=dict(id=a['id'],genus=gen9[i],gold=HUES[u],major=HUES[v],stable=bool(hit[i]),n=len(js),nRef=k,keepsMajority=bool(k>=3 and 2*nv>k),voteE=float((votes==u).mean()),voteC=float((votes==v).mean()),gap=float(gap.mean()),allRank=bool((gap>0).all()),strong=bool(a['strong']),ids=[test[j]['id']for j in js])
        rows0.append(row)
    for name,subset in [('all',rows0),('stable',[a for a in rows0 if a['stable']]),('robust',[a for a in rows0 if a['stable']and a['keepsMajority']])]:
        uniq={}
        for a in subset:uniq.setdefault((a['genus'],a['gold'],a['major']),[]).append(a)
        catalog=[]
        for group in uniq.values():
            v=group[0];catalog.append({**v,'gap':float(np.mean([t['gap']for t in group]))})
        votes=np.array([[a['n'],a['voteE'],a['voteC'],a['gap']]for a in catalog])
        catalogue[name]=dict(n=len(subset),groups=len(catalog),families=len({a['genus'].split('|')[0]for a in catalog}),winner=int((votes[:,1]>votes[:,2]).sum()),members=int(votes[:,0].sum()),votes=np.rint(votes[:,0]@votes[:,1:3]*4).astype(int).tolist(),equal=votes[:,1:].mean(0).tolist(),rank=sum(a['allRank']for a in subset))
    print(catalogue)
    with (D/'majority.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows0[0]));w.writeheader();w.writerows(rows0)
    # directional derivatives versus finite ablation
    q=np.load(d/'donors.npz');pred=np.load(D/'pred.npz')
    take=np.searchsorted(q['use'],4*E[:,None]+np.arange(4))
    full=y[E];cut=z['cut'][take].reshape(full.shape);target=full-cut
    true=(z['plus']-z['minus']).reshape(y.shape)[E]/.1
    cr=lambda a:a-a.mean(-1,keepdims=True)
    def axis(a):return np.array([t[...,label[i]]-t[...,ref[i]] for i,t in zip(E,a)])
    need(np.allclose(axis(target),top['total'],atol=1.e-5),'delta')
    def assess(a,t):
        x=a[:,:,1];u=t[:,:,1]
        def score(x,u):
            den=np.square(u).reshape(len(E),-1).mean(1);num=np.square(x-u).reshape(len(E),-1).mean(1)
            wt=weights9(fam9[E])
            return dict(gain=ci(1-(wt@num)/(wt@den)),sign=float((x*u>0).mean()))
        return dict(all=score(x,u),latin=score(x[:,0],u[:,0]),alias=score(x[:,1],u[:,1]))
    post={}
    for name in [*M,'measured']:
        v=true if name=='measured' else np.repeat(pred[name+'_sens'].reshape(len(test),2,1,11)[E],2,2)
        post[name]=dict(full=assess(cr(v),cr(target)),axis=assess(axis(v),axis(target)),wrong=assess(axis(v),top['wrong']))
        print(name,post[name]['axis']['all'],post[name]['full']['all'])
    save(D/'extra.json',dict(catalogue=catalogue,extrapolate=post))
if __name__=='__main__':extras(D/sys.argv[-1]/'local')
