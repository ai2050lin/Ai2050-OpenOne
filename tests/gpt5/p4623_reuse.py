from p4623_predict import *
@t.no_grad()
def run():
    f=checked23('predict1')
    u=np.load(f/'forecast.npz')
    d=t.from_numpy(np.load(f/'grad.npy')).cuda()
    v,n,h,last,A=loaded()
    ids=index(n,8,10)
    X,h0=tap(h[ids]);del h,h0
    T=X.reshape(n,2,s.W,-1)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    pre=tok.encode(prefix).ids;lo=len(pre)
    cells=[];signed=[];splits=[];err=[]
    for z,item in enumerate(v):
        names=[tok.encode(i).ids for i in item['names'][:2]]
        overlap=set(names[0])&set(names[1])
        masks=[]
        for m,x in enumerate(names):
            assert item['rows'][8+m]['ids'][:lo+len(x)]==pre+x
            groups=[0]*lo+[1 if y in overlap else 2 for y in x]+[3]*(s.W-lo-len(x))
            masks.append(np.array(groups))
        mat=t.as_tensor(np.eye(4)[masks].transpose(0,2,1),device='cuda',dtype=t.float64)
        xx=T[z].flatten(0,1)
        g=xx@xx.T
        for state in [0,1]:
            D=d[z,8*state:8*state+2].flatten(0,1)
            k=(g.double()*(D@D.T)).view(2,s.W,2,s.W)
            raw=t.einsum('amp,apbq,bnq->ambn',mat,k,mat).cpu().numpy()
            kg=raw.sum((1,3));idx=np.array([0,1])+state*8
            it=u['K'][z][np.ix_(idx,idx)]
            norm=np.sqrt(kg.diagonal())
            J=raw/norm[:,None,None,None]/norm[None,None,:,None]
            cc=J[0,:,1]
            delta=J[0,:,0]+J[1,:,1]-cc-cc.T
            diff=delta.sum(1)/delta.sum()
            err.extend([float(abs(cc.sum()-it[0,1]/np.sqrt(it[0,0]*it[1,1])).max()),abs(diff.sum()-1)])
            cells.append(cc);signed.append(diff)
        splits.append([int(item['same']),len(overlap)])
        if z%5==0:s.log('ledger '+str(z),12+z*80//n)
    assert max(err)<.002
    C0=np.array(cells).reshape(n,2,4,4);S0=np.array(signed).reshape(n,2,4)
    np.savez(s.out/'ledger.npz',similarity=C0,difference=S0,split=splits)
    res=dict(error=max(err))
    for k,sel in [('all',np.ones(n,bool)),('same',np.array(splits)[:,0]==1),('different',np.array(splits)[:,0]==0)]:
        # symmetric accounting of cross terms
        Y=C0[sel]
        res[k]=dict(n=int(sel.sum()),sharedTokens=float(np.mean(np.array(splits)[sel,1])),cos=Y.sum((2,3)).mean(0).tolist(),part=((Y+Y.transpose(0,1,3,2))/2).sum(-1).mean(0).tolist(),delta=S0[sel].mean(0).tolist())
        print(k,res[k])
    write(s.out/'ledger.json',res)
if __name__=='__main__':start23(run)
