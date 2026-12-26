from p4636_capture import *
def gradname(grad,n):
    # align by distance from the end of the name
    pos=(n[:,None]+2-np.arange(11))%22
    d=grad.transpose(0,2,1,3)[np.arange(len(n))[:,None],pos]
    d*= (np.arange(11)<n[:,None])[:,:,None,None]
    return d.transpose(0,2,1,3)
def center(a):return a-a.mean(-1,keepdims=True)
def expand(z):
    u=np.zeros(z.shape[:-1]+(11,),dtype=z.dtype);u[...,COL]=z
    return center(u)
def deriv(g,v):return expand(-.75*np.einsum('ncpd,npd->nc',g,v,dtype='d'))
def prepare():
    check_write(H,4<<30)
    assert not (H/'lock.json').exists()and not (H/'test1').exists()
    p=valid36('early1');fit=valid36('fit1')
    doc=read(H/'design.json');rr=doc['rows'];n=np.array([r['n']for r in rr]);N=len(rr)
    tr=np.array(chosen(rr,True));ts=np.array(chosen(rr,False));fam=np.array([r['group']for r in rr])
    assert tr.tolist()==read(fit/'audit.json')['ix']
    V=np.load(fit/'V.npy');g=gradname(np.load(fit/'grad.npy',mmap_mode='r'),n[tr])
    print('forecast train',g.shape,flush=True)
    y0,y1=np.load(fit/'y.npy').astype(float);delta=center(y1-y0);nat=center(y0)
    ft=np.load(p/'feat.npz')
    char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in rr]).toarray()
    K={k:kernel(v)for k,v in dict(char=char,x0=ft['x0'],x8=ft['x8'],x14=ft['x14']).items()}
    def op(k):
        w=operator(K[k],tr)
        for f in set(fam[tr]):
            keep=fam[tr]!=f
            w[tr[~keep]]=0
            w[np.ix_(tr[~keep],np.where(keep)[0])]=operator(K[k],tr[keep])[tr[~keep]]
        return w
    valid=np.arange(11)<n[:,None]
    def positional(a):
        # OOF by construction for calibration
        out=np.zeros((N,11,1024),dtype='f')
        def mean(keep):return a[keep].sum(0)/valid[tr[keep]].sum(0)[:,None].clip(1)
        out[ts]=mean(np.ones(len(tr),bool))
        for f in set(fam[tr]):out[tr[fam[tr]==f]]=mean(fam[tr]!=f)
        return out*valid[:,:,None]
    A=positional(V)
    vals={'mean':A};effect={'mean':np.tile(delta.mean(0),(N,1))};base={'mean':np.tile(nat.mean(0),(N,1))}
    for k in ['x0','x8','x14']:
        proxy=np.load(p/('proxy'+k[1:]+'.npy'))
        vals[k]=proxy+positional(V-proxy[tr])
    for k in K:
        W=op(k)
        effect[k]=W@delta;base[k]=W@nat
        if k=='x14':
            r=V-np.load(p/'proxy14.npy')[tr]
            vals['ridge']=(np.load(p/'proxy14.npy')+(W.astype('f')@r.reshape(len(tr),-1)).reshape(N,11,1024))*valid[:,:,None]
            pred=(W.astype('f')@g.reshape(len(tr),-1)).reshape(N,10,11,1024)
            pred*=valid[:,None,:,None]
            np.save(H/'ghat.npy',pred)
            effect['product']=deriv(pred,vals[k]);effect['gMeanV']=deriv(pred,A)
            effect['ridgeProduct']=deriv(pred,vals['ridge'])
            effect['common']=deriv(np.broadcast_to(g.mean(0),pred.shape),vals[k])
    print('gradient forecast',time.strftime('%T'),flush=True)
    # Fit each independent contrast to white on group-out training predictions.
    def cw(x):return x[:,COL]-x[:,9,None]
    coef=[];cal=[]
    for j in range(10):
        x=np.stack([np.ones(N),cw(effect['product'])[:,j],cw(effect['x14'])[:,j]],1)
        w=np.linalg.solve(x[tr].T@x[tr]+np.diag([0,.1,.1]),x[tr].T@cw(delta)[:,j])
        cal.append(x@w);coef.append(w.tolist())
    effect['cal']=expand(np.stack(cal,1))
    cls=y0.argmax(1);cnt=np.bincount(cls,minlength=11)
    y=np.eye(11)[cls];R=cnt[cls]*max(1,(cnt>0).sum())/len(cls)
    weights=K['x14'][:,tr]@np.linalg.solve(K['x14'][np.ix_(tr,tr)]+np.diag(.1*R),y)
    base['balanced']=center(weights)
    assert all(np.isfinite(v).all()for v in [*vals.values(),*effect.values(),*base.values(),pred])
    for key,pack in [('v',vals),('effect',effect),('base',base)]:np.savez(H/(key+'.npz'),**pack)
    files=[p/'done.json',fit/'done.json',H/'design.json',H/'forecast.md',H/'protect.md',H/'ghat.npy',H/'v.npz',H/'effect.npz',H/'base.npz',*[Path(__file__).with_name('p4636_'+k+'.py')for k in ['base','capture','predict','early']]]
    write(H/'lock.json',dict(time=time.strftime('%F %T'),tr=tr.tolist(),ts=ts.tolist(),cal=coef,counts=cnt.tolist(),files={str(w.relative_to(ROOT)):sha(w)for w in files}))
    print('locked',len(ts),cnt)
if __name__=='__main__':prepare()
