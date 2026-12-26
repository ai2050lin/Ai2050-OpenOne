from p4641_path import *
def evaluate():
    check_write(Z,1<<26);p=valid41('reload1');v=valid41('probe1')
    rr=read(L/'design.json')['rows'];info=read(v/'info.json');pp=info['panel']
    assert all([b,a]==pp[i^1][:2] and rr[a]['gold']==rr[b]['gold']!=5 for i,(a,b,e) in enumerate(pp))
    audit=read(p/'audit.json');assert audit['adapter']==sha(v/'adapters.npz')
    x=np.load(p/'scores.npy').astype('d');base=x[:,0];arms=dict(zip(audit['arms'],x.swapaxes(0,1)))
    u=base.copy();u[:,:,5]+=(1+np.delete(base[:,0,:11],5,axis=1).max(1)-base[:,0,5])[:,None];arms['uniform']=u
    def classify(v):
        top=v[:,:,:11].argmax(2);top[:,32:36]=v[:,32:36,11:13].argmax(2)
        return top
    raw=classify(base);gold=np.array([rr[i]['gold']for i,j,k in pp])
    family=np.array([rr[i]['group']for i,j,k in pp])
    cases=[dict(names=[rr[z]['name']for z in [i,i+1,j,j+1]],gold=int(gold[r]),classes={k:classify(v)[r].tolist()for k,v in arms.items()})for r,(i,j,e) in enumerate(pp)]
    pick=np.load(v/'tape.npz')['pick'];out=dict(cases=cases,pick=pick.tolist())
    for nq in [5,7]:
        ok=(raw[:,:4*nq]==gold[:,None]).all(1)
        assert (ok[::2]==ok[1::2]).all()
        if nq==5:assert [z['ok']for z in read(L/'guard.json')['cases']]==ok.tolist()
        for c,q in zip(cases,ok):c['ok'+str(nq)]=bool(q)
        guard=[[2,3,6,7],[j for j in range(8,4*nq)if j%4>1],list(range(28,32)),list(range(32,36)),[36,37]]
        block=dict(n=int(ok.sum()),families=len(set(family[ok])),arms={},matched={},picks=pick[ok].tolist())
        match={}
        for key,y in arms.items():
            label=classify(y)
            damage=np.stack([(label[:,g]!=raw[:,g]).sum(1)for g in guard],-1)
            safe=damage.sum(1)==0
            sci=label[:,:nq*4:4]==5;alias=label[:,1:nq*4:4]==5
            taught=sci[:,:2].all(1);target=sci.all(1)&alias.all(1)
            match[key]=taught,damage.sum(1)
            rec={}
            for k,m in [('eligible',ok),('raw',np.ones(42,bool))]:
                count=lambda a:int((m&a).sum())
                both=lambda a:int((m&a).reshape(-1,2).all(1).sum())
                rec[k]=dict(n=int(m.sum()),taught=count(taught),sci=count(sci.all(1)),alias=count(alias.all(1)),aliasAB=count(alias[:,:2].all(1)),target=count(target),safe=count(safe),safeTaught=count(taught&safe),wide=count(sci.all(1)&safe),strict=count(target&safe),both=both(target&safe),bothWide=both(sci.all(1)&safe),damage=damage[m].sum(0).tolist(),byQ=sci[m].sum(0).tolist())
            block['arms'][key]=rec
        for k in ['static','dynamic','explicit']:
            m=ok&match[k][0]&match['two'][0]
            block['matched'][k]=dict(n=int(m.sum()),dual=int(match['two'][1][m].sum()),control=int(match[k][1][m].sum()))
        out[str(nq)]=block
    write(Z/'guard.json',out)
    print(out['7']['arms']['two'])
if __name__=='__main__':evaluate()

