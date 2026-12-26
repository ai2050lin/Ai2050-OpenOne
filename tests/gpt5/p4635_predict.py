from p4635_base import *
def kernel(v):
    x=flat(np.asarray(v))
    w=x@x.T
    return (w+w*w)*.5
def operator(K,tr):
    w=np.linalg.solve(K[np.ix_(tr,tr)]+np.eye(len(tr))*.1,K[tr]).T
    return w+(1-w.sum(1,keepdims=True))/len(tr)
def pack(y):
    return np.concatenate([y[:1],y[1:7]-y[0]],0).transpose(1,0,2).astype(float)
def enc(doc,p):
    rr=doc['rows'];n=len(rr);f=np.load(p/'feature.npz')
    L=np.eye(12)[[o['n'] for o in rr]]
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name'] for o in rr]).toarray()
    K={k:kernel(x)for k,x in dict(length=L,char=char,x0=f['x0'],x8=f['x8'],x14=f['x14']).items()}
    for k in ('local','jet'):
        K[k]=kernel(f[k].transpose(1,0,2,3).reshape(n,-1))
    K['mix']=(K['x8']+K['jet']+K['local'])/3
    return K
def main():
    check_write(J,2<<30)
    assert not (J/'lock.json').exists() and not (J/'grad2').exists()
    doc=read(J/'design.json');rr=doc['rows']
    p=done('early1');gr=done('grad1');q=done('fit1')
    tr=np.array(read(q/'audit.json')['ix'])
    assert tr.tolist()==read(gr/'audit.json')['ix']==[i for i,o in enumerate(rr) if o['train']]
    fam=np.array([o['group']for o in rr]);n=len(rr);ts=np.where([not o['train']for o in rr])[0]
    assert not set(fam[tr])&set(fam[ts])
    K=enc(doc,p);A=pack(np.load(q/'y.npy'));grad=np.load(gr/'grad.npy')
    jet=np.load(p/'jet.npy',mmap_mode='r')
    def op(k):
        w=operator(K[k],tr)
        for famid in set(fam[tr]):
            val=fam[tr]==famid
            w[tr[val]]=0
            w[np.ix_(tr[val],np.where(~val)[0])]=operator(K[k],tr[~val])[tr[val]]
        return w
    # Training rows are out-of-family for both readouts and gradients.
    direct={'mean':np.tile(A.mean(0),(n,1,1))}
    for k in K:
        w=op(k)if k in ['mix','x8'] else operator(K[k],tr)
        direct[k]=(w@A.reshape(len(tr),-1)).reshape(n,7,11)
        if k=='x8':
            ghat=(w.astype('f')@grad.reshape(len(tr),-1)).reshape(n,11,-1)
            ghat*=np.arange(11)[None,:,None]<np.asarray([r['n']for r in rr])[:,None,None]
            np.save(J/'ghat.npy',ghat)
    dot=lambda g,v:np.einsum('ntd,anrtd->nar',g,v,dtype='d').reshape(n,6)
    pred=dot(ghat,jet.reshape(3,n,2,11,-1))
    local=dot(ghat,np.load(p/'local.npy',mmap_mode='r').reshape(3,n,2,11,-1))
    raw=direct['mix'][:,1:,10]-direct['mix'][:,1:,9]
    cal=pred.copy();target=A[:,1:,10]-A[:,1:,9]
    pars=[]
    for j in range(6):
        x=np.stack([np.ones(n),pred[:,j],raw[:,j]],1)
        w=np.linalg.solve(x[tr].T@x[tr]+np.diag([0,.1,.1]),x[tr].T@target[:,j])
        pars.append(w.tolist());cal[:,j]=x@w
    assert np.isfinite(cal).all()and np.isfinite(pred).all()
    np.savez(J/'forecast.npz',**direct,gradJet=pred,gradLocal=local,cal=cal)
    files=[J/'forecast.npz',J/'ghat.npy',J/'design.json',J/'design.md',p/'done.json',q/'done.json',gr/'done.json',*[Path(__file__).with_name('p4635_'+k+'.py')for k in ['predict','grad','early','actual','base']]]
    write(J/'lock.json',dict(time=time.strftime('%F %T'),files={str(w.relative_to(ROOT)):sha(w)for w in files},train=tr.tolist(),test=ts.tolist(),cal=pars))
    print('sealed',len(ts),float(abs(pred).max()))
if __name__=='__main__':main()
