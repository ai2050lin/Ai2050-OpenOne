from p4620_forecast import *
def extra():
    f=read(B/'more.json')
    assert f['sha']==sha(B/'more.npz')and f['code']==sha(Path(__file__).with_name('p4620_extra.py'))
    assert f['time']<time.strftime('%F %T',time.localtime((B/'edit2/scores.npy').stat().st_mtime))
    sol=np.load(B/'more.npz');e=np.load(B/'panel.npz')
    def value(y):
        p=y[:,:,12:14+1:2,:11]
        return np.stack([gain(p),p[np.arange(51),:,:,new[test]]-rival(p).max(-1),
            *[gain(y[:,:,j:j+3:2,:11])for j in (13,16,17)],*[y[:,:,j:j+3:2,11]-y[:,:,j:j+3:2,12]for j in (20,21)]],-1)
    actual=value(e['edited'][2])-value(e['base'])
    res={};d={}
    for k,z in zip(['zero','prior','lex','emb','hs8','hs19','oracle'],[np.zeros_like(actual),*sol['pred'],sol['source']]):
        mse=((z-actual)**2).mean((1,2))
        d[k]=mse
        res[k]=np.sqrt(summary(mse,test)).tolist()
        print(k,np.round(res[k],3))
    res['advantages']={k:ci(d[k]-d['hs19'],test) for k in ('prior','lex','zero')}
    write(B/'more-results.json',res)
def inspect():
    d=checked('edit2')
    y=np.load(d/'scores.npy')
    q=np.load(B/'capture1/base.npy')
    rr=read(B/'rows.json')
    gold=np.array([r['answer']for r in rr[612:852]])
    assert (gold==np.array([r['answer']for r in rr[1464:]])).all()
    h=np.stack([q[612:,11:],np.load(d/'attr.npy')[:,11:]])
    pred=h.argmax(-1)
    mixed=pred[0]!=pred[1]
    print('eligibility',np.bincount(gold),(pred==gold).sum(1),(pred==gold).all(0).sum(),mixed.sum())
    attr=dict(count=np.bincount(gold).tolist(),hit=(pred==gold).sum(1).tolist(),predAlt=(pred==0).sum(1).tolist(),both=count((pred==gold).all(0)),changed=count(mixed))
    z=np.array([v['name'].split()[0]for v in rr[612:852]])
    uniq=np.unique(z);G=np.stack([(z==g)for g in uniq]).astype(float)
    W=G@(pred==gold).astype(float).T
    ix=boot(len(uniq));mask=G.sum(1)
    attr['ci']=np.quantile(W[ix].sum(1)/mask[ix].sum(1)[:,None],[.025,.975],axis=0).T.tolist()
    lab=np.load(B/'capture1/labels.npy')
    # Replay reference signed boundaries for each fixed q5 gradient.
    def measured(x):
        a=x[:,:,:12].reshape(-1,51,3,4,13)[:,:,[0,0,0,1,2,1,1]]
        v=np.take_along_axis(a,lab[None],-1)
        return v[...,0]-v[...,1]
    delta=measured(y[1:7].astype(float))-measured(y[:1].astype(float))
    delta=delta.reshape(3,2,51,7,4).transpose(0,2,1,3,4)
    sol=np.load(B/'solver.npz')
    assert np.max(abs(measured(y[:1]).reshape(51,28)-sol['base']))<.002
    estimate=sol['change'].reshape(delta.shape)
    res={'attr':attr}
    for j,k in enumerate(['teach','color','all']):
        true=delta[j];taylor=estimate[j]
        res[k]=dict(rmse=np.sqrt(summary(((true-taylor)**2).mean((1,3)),test)).tolist(),
            zero=np.sqrt(summary((true**2).mean((1,3)),test)).tolist())
    print('q5 nonlinear error',np.round(res['all']['rmse'],3),'zero',np.round(res['all']['zero'],3))
    write(B/'diag.json',res)
if __name__=='__main__':
    check_write(B,1<<23)
    inspect();extra()
