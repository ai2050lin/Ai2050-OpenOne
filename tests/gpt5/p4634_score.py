from p4634_predict import *
from p4632_score import interval,ci
from p4633_identity import contrast
from p4632_facts import collect,ok
def cluster(f,x):
    f=np.asarray(f);x=np.asarray(x)
    return np.asarray([x[f==g].mean(0)for g in sorted(set(f))])
def ci34(f,x,a=.05):return ci(cluster(f,x),a)
def relative(f,x,b,a=.05):
    if len(set(f))<2:return [float(1-np.mean(x)/max(np.mean(b),1e-20)),None,None]
    return interval(cluster(f,b-x),cluster(f,b),a)
def flat(x):
    x=x.reshape(len(x),-1).astype(float)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def stats(x):
    return np.array([np.mean(x),np.std(x),*np.quantile(x,[0,.25,.5,.75,1])]).tolist()
def score():
    check_write(F,2<<30)
    for path,h in read(F/'lock.json')['files'].items():assert sha(ROOT/path)==h
    rr=combined()['rows'];n=len(read(F/'design.json')['rows'])
    pred=np.load(F/'pred.npz');lock=read(F/'lock.json')
    tr=np.array(lock['train'])
    steps=['fit1','test1']
    if (F/'ctrl1/done.json').exists():steps+=['ctrl1']
    y=np.full((6,len(rr),11),np.nan);ref=np.full((len(rr),11),np.nan)
    st=np.zeros((n,14*5120),np.float32)
    idx=[]
    for j,stage in enumerate(steps):
        d=valid(stage);a=read(d/'audit.json');ix=a['ix'];idx+=ix
        if j:assert a['lock']==sha(F/'lock.json')
        y[:len(a['arms']),ix]=np.load(d/'y.npy');ref[ix]=np.load(d/'ref.npy')
        if j<2:st[ix]=np.load(d/'gr.npy').reshape(len(ix),-1)
    assert sorted(idx)==list(range(len(rr)if len(steps)==3 else n))
    Y=y[:,:n,10]-y[:,:n,9];z=outputs(y[:,:n])
    gold=np.array([o['gold']for o in rr])
    f=np.array([o['group']for o in rr]);cols=lock['cols']
    natural_error=max(float(np.ptp(y[0,[i for i in idx if (rr[i]['frame'],rr[i]['tf'])==key]],0).max())for key in set((rr[i]['frame'],rr[i]['tf'])for i in idx))
    assert natural_error<.002
    out=dict(error=natural_error,cols=cols,local={},pairs={},prediction={})
    for tf,form in [(0,0),(1,0),(0,1)]:
        for k in sorted(set(o['id']for o in rr if o['tag']=='local'and o['tf']==tf and o['form']==form)):
            ii=np.array([i for i,o in enumerate(rr)if o['tag']=='local'and o['tf']==tf and o['form']==form and o['id']==k])
            assert len(ii)==6
            r=rr[ii[0]];m=r['names'][1]
            out['local'][str(tf)+'/'+m]=dict(l=r['length'],gold=r['gold'],refCorrect=int((ref[ii].argmax(-1)==gold[ii]).sum()),gap=Y[:,ii].mean(1).tolist(),yellow=(y[:,ii].argmax(-1)==10).sum(1).tolist(),effect=z[ii].mean(0).tolist(),pred=pred['local'][ii].mean(0).tolist(),frames=Y[:,ii].tolist(),tops=y[:,ii].argmax(-1).tolist())
    def mainix(frame=0,tags=('train','test')):
        return np.array([i for i,o in enumerate(rr)if o['tag']in tags and o['kind']=='main'and o['frame']==frame]).reshape(-1,2)
    a=mainix();b=mainix(0,['test']);c=mainix(1,['test'])
    assert (gold[a]==[10,9]).all()and all(rr[i]['genus']==rr[j]['genus']for i,j in a)
    assert all(rr[i]['id']==rr[j]['id']for i,j in zip(b.ravel(),c.ravel()))
    eq=lambda pairs:np.array([rr[i]['length']==rr[j]['length']for i,j in pairs])
    good=lambda pairs:(ref[pairs].argmax(-1)==gold[pairs]).all(1)
    for key,u in [('equal',a[eq(a)]),('all',a),('test',b[eq(b)]),('other',c[eq(c)]),('correct',a[good(a)]),('equalCorrect',a[good(a)&eq(a)]),('correctBoth',b[good(b)&good(c)&eq(b)])]:
        if not len(u):out['pairs'][key]={'n':0};continue
        fam=f[u[:,0]];diff=z[u[:,0]]-z[u[:,1]]
        out['pairs'][key]=dict(n=len(u),nf=len(set(fam)),gap=[ci34(fam,h,.05/3 if j==2 and key=='equal'else .05)for j,h in enumerate(diff.T)],rms=np.sqrt(np.mean(diff**2,axis=0)).tolist(),positive=(diff>0).sum(0).tolist(),byColor=[z[h].mean(0).tolist() for h in u.T])
    for key,ii in [('test',b.ravel()),('other',c.ravel()),('local',[i for i,o in enumerate(rr)if o['tag']=='local'and not o['tf']and not o['form']and o['id']!='ACFI'])]:
        fam=f[ii];errs={k:(z[ii]-pred[k][ii])**2 for k in pred.files}
        out['prediction'][key]={k:dict(gain=[relative(fam,w,base,.05/3 if j==2 else .05)for j,(w,base)in enumerate(zip(err.T,errs['mean'].T))],rms=np.sqrt(cluster(fam,err).mean(0)).tolist(),sign=((pred[k][ii]*z[ii])>0).mean(0).tolist())for k,err in errs.items()}
        out['prediction'][key]['vs']={k:relative(fam,errs['local'][:,2],errs[k][:,2],.05/3)for k in ['length','char','x0','x8']}
    v=b.ravel();w=c.ravel()
    U=st[tr].mean(0);X=st[v]
    out['state']=dict(energy=relative(f[v],np.sum((X-U)**2,1),np.sum(X**2,1)),cos=stats(flat(X)@flat(U[None])[0]),within=stats((flat(X)*flat(st[w])).sum(-1)),crossEffectCorr=np.diag(np.corrcoef(z[v].T,z[w].T)[:6,6:]).tolist(),distribution=[stats(h) for h in z[v].T],rms=np.sqrt(np.mean(z[v]**2,0)).tolist(),positive=(z[v]>0).sum(0).tolist(),natural=Y[0,v].mean().item(),yellow=(y[:,v].argmax(-1)==10).sum(1).tolist(),align=ci34(f[v],abs(z[v,2]-z[v,5])),shuffle=ci34(f[v],abs(z[v,2])-abs(z[v,4])),corr=float(np.corrcoef(z[v,2],z[v,5])[0,1]))
    np.savez(F/'readout.npz',y=y[:,:n],ref=ref[:n],test=b,other=c,allpairs=a,z=z)
    write(F/'summary.json',out)
    if len(steps)==3:identity(rr,y,ref,gold,f)


def identity(rr,y,ref,gold,f):
    out={}
    pool=read(D/'pool.json')
    scr=collect('screen1',pool);cfm=collect('confirm1',pool)
    by={o['id']:i for i,o in enumerate(pool)if not o['k']}
    def eligible(i):
        j=by[rr[i]['id']]
        return ok(scr[j],pool[j],1) and ok(cfm[j],pool[j],1)
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['names'][1]for o in rr])
    length=np.array([o['length'][1] for o in rr])
    for code,pairs in combined()['match'].items():
        ix=np.array(pairs)
        assert (gold[ix[:,:,0]]==gold[ix[:,:,1]]).all() and ((gold[ix[:,0,0]]==gold[ix[:,1,0]])==(code=='011')).all()
        fam=f[ix[:,0,0]];assert (fam==f[ix[:,1,0]]).all()
        def gap(x):return contrast(x[:,:,0],x[:,:,1])
        a=y[1:4].transpose(1,0,2)-y[0,:,None]
        a-=a.mean(-1,keepdims=True)
        cur=gap(a[ix])
        b=ref-ref.mean(-1,keepdims=True)
        nat=gap(b[ix])
        L=length[ix]
        dl=(abs(L[:,:,0]-L[:,::-1,1])-abs(L[:,:,0]-L[:,:,1])).mean(1)
        cs=sum((char[ix[:,k,0]].multiply(char[ix[:,k,1]]-char[ix[:,1-k,1]])).sum(axis=1).A1 for k in [0,1])/2
        tie=(abs(cs)<1e-10)&(dl==0)
        good=(ref[ix].argmax(-1)==gold[ix]).all((1,2))
        old=np.array([all(eligible(i)for i in pair[:,0])for pair in ix])
        def sub(h):return [int(h.sum()),len(set(fam[h])),ci34(fam[h],cur[h])]if h.any() else [0,0,None]
        out[code]=dict(n=len(ix),nf=len(set(fam)),functional=ci34(fam,cur,.05/3),natural=ci34(fam,nat),char=ci34(fam,cs),length=ci34(fam,dl),wins=int(sum(cur>0)),ties=sub(tie),correct=sub(good),prior=sub(old),both=sub(good&old),priorTie=sub(old&tie),per=cur.tolist(),qual=old.tolist())
    write(F/'identity.json',out)
if __name__=='__main__':score()
