from p4592_tables import *
def structure(split,free=False):
    tag=split+('_free' if free else '')
    mat,base,fam,sub=tables(split,free)
    records=jsonread(D/'panel.json')['groups'];which=idx(split)
    gold=np.repeat([records[i]['gold'][0]for i in which],2)
    dev=cent(tables('dev')[0]);mean=dc(dev).reshape(24,2,6,6,11).mean(0)
    form=np.array([1,-1,-1,1,1,-1])/np.sqrt(6)
    F=np.outer(form,form);H=np.eye(6)-F
    wt=weights9(fam)
    def sq(v):return (v*v).reshape(len(fam),-1).sum(1)
    def root(z):return ci(np.sqrt(wt@((z*z).reshape(len(fam),-1).mean(1))))
    def routine(z):
        u=dc(z).transpose(0,3,1,2);den=sq(u)
        ratio=lambda v:ci((wt@v)/np.maximum(wt@den,1e-20))
        report={'form':ratio((form@u@form* (form@u@form)).sum(1)),'withoutForm':ratio(sq(H@u@H))}
        # Best common left and right subspaces for all colors; bounds vs one simultaneous projection
        A=(u@u.swapaxes(-1,-2)).sum(1);B=(u.swapaxes(-1,-2)@u).sum(1)
        v=np.linalg.eigh(A)[1];w=np.linalg.eigh(B)[1]
        for r in [1,2]:
            p=v[:,:,-r:];q=w[:,:,-r:]
            a=p.transpose(0,2,1)[:,None]@u;b=u@q[:,None]
            report['rank'+str(r)]={'bound':ratio(np.minimum(sq(a),sq(b))),'achieved':ratio(sq(a@q[:,None]))}
        s=np.linalg.svd(H@u@H,compute_uv=False)
        report['remainingRank1Tail']=ci((wt@(s[:,:,1:]**2).sum((1,2)))/(wt@sq(H@u@H)))
        return report
    z=cent(mat);result={'output':routine(z)}
    u=dc(z);a=np.tile(mean,(len(mat)//2,1,1,1))
    den=sq(u)
    # Each color gets an oracle amplitude on the mean developmental interaction.
    numerator=((u*a).sum((1,2))**2/np.maximum((a*a).sum((1,2)),1e-14)).sum(1)
    result['devDirectionOracle']=ci((wt@numerator)/(wt@den))
    result['devDirect']=ci(1-(wt@sq(u-a))/(wt@den))
    if split!='old':
        d=D/('test1' if split=='test'else 'dev1')/'local'
        for l in [8,20,26,32]:
            block=np.load(d/f'local{l}.npy')[sub].astype(float).reshape(len(fam),6,6,6,11)
            for j,key0 in enumerate(['raw','mass','equal','attention','mlp','post']):result[f'B{l}_{key0}']=routine(cent(block[:,:,:,j]))
    # Nonrecipient donors, fixed form comparisons. Average the two orderings per question.
    def square(k0,k1,v0,v1):return z[:,k0,v0]+z[:,k1,v1]-z[:,k0,v1]-z[:,k1,v0]
    direct=[3,4];other=[2,5]
    for label0,terms in [('same',[square(*x,*x)for x in (direct,other)]),('different',[square(*direct,*other),square(*other,*direct)])]:
        v=np.stack(terms,1)
        signed=v[np.arange(len(gold)),:,gold].mean(1)*1.1
        result[label0]=dict(rms=root(v),signed=ci(wt@signed))
    result['four']=spec(z[:,2:,2:],fam,False)[0]
    # Same-form 3x3 and opposite-form 3x3, pooled squared energy.
    for tag0,f in [('sameForm',0),('crossForm',1)]:
        groups=[[0,3,4],[1,2,5]]
        a=np.stack([z[:,g][:,:,groups[i^f]]for i,g in enumerate(groups)],1).reshape(-1,3,3,11)
        result[tag0]=spec(a,np.repeat(fam,2),False)[0]
    save(D/(tag+'Structure.json'),result)
    print(tag,result['output'],result['devDirectionOracle'],result['devDirect'],result['same'],result['different'])
if __name__=='__main__':
    for name in sys.argv[1:]:structure(name.split('_')[0],'_'in name)
