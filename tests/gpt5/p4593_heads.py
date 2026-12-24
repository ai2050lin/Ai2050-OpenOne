from p4593_score import *
def read(d):
    def a(k):return np.load(d/(k+'.npy')).astype(float)
    A,Ac,B,amp=map(a,['A','Ac','B','amp'])
    return A.reshape(-1,6,40,11),Ac.reshape(-1,6,40,11),B.reshape(-1,6,40,11,11),amp.reshape(-1,6,6,1)
def local(d,l):
    return cent(np.load(d/f'local{l}.npy').reshape(-1,6,6,10,11).astype(float)).transpose(3,0,1,2,4)
def heads(d):
    A,Ac,B,amp=read(d);act=local(d,8);B=cent(B)
    raw=obtain(A,B);mass=obtain(Ac,B);n=len(A)
    need(n in [360,48],'size')
    report={}
    for k,r,tar in zip(['raw','mass','equal'],[raw,mass,mass*amp],act[:3]):
        e=abs(tar-r);rel=np.linalg.norm(e)/np.linalg.norm(tar)
        report[k]=dict(max=float(e.max()),rel=float(rel),interactionRel=float(np.linalg.norm(dc(r-tar))/np.linalg.norm(dc(tar))))
        need(e.max()<.0002 or rel<.0001,'exact')
    doc=jsonread(D/'panel.json')
    q=np.load(d/'cases.npy')
    lengths=np.array([doc['rows'][i]['end']-5 for i in q[:,0]])
    for label,a in [('raw',A),('mass',Ac)]:
        a=a-a.mean(1,keepdims=True);b0=B-B.mean(1,keepdims=True);target=obtain(a,b0)
        need(abs(target-dc(raw if label=='raw'else mass)).max()<1.e-9,'double center')
        # Exact signed inner product of each piece and head with the full interaction.
        signed=np.einsum('nijk,niht,njhtk->nht',target,a,b0,optimize=True)
        en=np.einsum('niht,niht->nht',a,a)*np.einsum('njhtk,njhtk->nht',b0,b0)
        byhead=np.einsum('niht,njhtk->nhijk',a,b0,optimize=True)
        den=(target**2).sum((1,2,3));total=den.sum()
        need(abs(signed.sum((1,2))-den).max()<1.e-9,'balance')
        headShare=signed.sum((0,2))/total;rank=np.argsort(-headShare)
        pool=np.where(np.arange(11)[None]==lengths[:,None]-1,2,np.where(np.arange(11)[None]==0,0,1))
        parts=np.stack([(signed*(pool[:,None]==i)).sum((1,2))for i in range(3)],1)
        S=np.linalg.svd(target.transpose(0,3,1,2),compute_uv=False)
        correct=np.linalg.norm(byhead.sum(1)-target)/np.linalg.norm(target)
        detail=dict(top=rank[:8].tolist(),signed=headShare.tolist(),wholeEnergy=((byhead**2).sum((0,2,3,4))/total).tolist(),
          positive=float(np.maximum(signed,0).sum()/total),negative=float(np.minimum(signed,0).sum()/total),
          isolated=float(en.sum()/total),piece=(parts.sum(0)/total).tolist(),first=float((S[...,0]**2).sum()/total),
          second=float((S[...,:2]**2).sum()/total),identity=float(correct))
        if n==360:
            ratio=lambda v:ci((WTS@v.reshape(30,-1).sum(1))/(WTS@den.reshape(30,-1).sum(1)))
            train=jsonread(D/'devHeads.json')[label+'Factors'];chosen=train['top'][:5]
            fixed=byhead[:,chosen].sum(1);baseline=byhead.mean(1)*5
            detail.update(train5=chosen,train5signed=ratio(signed[:,chosen].sum((1,2))),train5gain=ratio(den-((fixed-target)**2).sum((1,2,3))),
                energy5=ratio(den-((byhead[:,np.argsort(-np.array(train['wholeEnergy']))[:5]].sum(1)-target)**2).sum((1,2,3))),
                order5=ratio(den-((byhead[:,:5].sum(1)-target)**2).sum((1,2,3))),
                partsCI=[ratio(x)for x in parts.T])
            rng=np.random.default_rng(4593)
            u=byhead.transpose(1,0,2,3,4).reshape(40,-1)
            gram=u@u.T/total;ix0=np.argsort(rng.uniform(size=(10000,40)),axis=1)[:,:5]
            draws=2*headShare[ix0].sum(1)-gram[ix0[:,:,None],ix0[:,None,:]].sum((1,2))
            detail['random5']=np.quantile(draws,[.025,.5,.975]).tolist()
            matched=np.array([np.where(a==b)[0][0]for a,b in zip(np.broadcast_to(rank,(len(chosen),40)),chosen)])
            detail['rankInTest']=(1+matched).tolist()
            np.savez(D/(label+'HeadPiece.npz'),signed=signed,energy=en,den=den,parts=parts,length=lengths)
        report[label+'Factors']=detail
    report['lens']=dict(b8raw=float(np.linalg.norm(dc(raw))),b8mass=float(np.linalg.norm(dc(mass))))
    print({k:report[k]for k in ['raw','mass','equal','massFactors']})
    save(D/('devHeads.json'if n==48 else 'heads.json'),report)
if __name__=='__main__':heads(verified(sys.argv[1]))
