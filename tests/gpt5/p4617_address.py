from p4617_metrics import *
def margin(y):
    a=np.arange(len(y))
    return y[a,...,new]-y[a,...,g]
def evaluate():
    check_write(J,1<<24)
    d=data('edit1')
    f=np.load(d/'edit.npz')
    y=f['scores'].astype(float)
    k=np.load(J/'capture2/kernel.npy')
    gain=margin(y)-np.concatenate([margin(base17[:,:4])[:,:,None],np.repeat(margin(f['base'])[:,None],4,1)],-1)
    assert gain.shape==(101,4,5)
    train=gain[:,:,0];effect=gain[:,:,1:]
    pred=k[:,:4,4:]*f['rate'][:,:,None]
    newwin=y[:,:,:, :].argmax(-1)==new[:,None,None]
    oldwin=y.argmax(-1)==g[:,None,None]
    def detail(a):
        return np.stack([np.stack([a[:,r,r^i] for i in range(4)],-1)for r in range(4)],1).reshape(101,2,2,4)
    act=detail(effect);first=detail(pred)
    # same form A/B, cross form A/B. No target exposed during evaluation forward.
    gap=act[:,:,:,::2]-act[:,:,:,1::2];p=first[:,:,:,::2]-first[:,:,:,1::2]
    answer=detail(newwin[:,:,1:]);stable=detail(oldwin[:,:,1:])
    margins=gap.mean(2)
    assert (np.diagonal(k,axis1=1,axis2=2)[:,:4]*f['rate']-2).__abs__().max()<1e-7
    out={}
    for name,idx in strata17().items():
        s=out[name]=dict(n=len(idx),nf=len(np.unique(families[idx])),nTeaches=4*len(idx),
          posRate=float((train[idx]>0).mean()),trainGain=ci(train[idx].mean(1),idx),newTeachers=int(newwin[idx,:,0].sum()),
          rmse=float(np.sqrt(summary(((effect-pred)**2).mean((1,2))[idx],idx))),
          zero=float(np.sqrt(summary((effect**2).mean((1,2))[idx],idx))))
        for j,label in enumerate(['latin','common']):
            src=act[:,j];selector=gap[:,j];hat=p[:,j]
            def stats(v):return ci(v[idx],idx)
            success=(answer[:,j,:,[0,2]].all(0)&stable[:,j,:,[1,3]].all(0)).all(-1)
            assert len(success)==101
            s[label]=dict(actual=stats(src.mean(1)),gap=stats(selector.mean(1)),hat=stats(hat.mean(1)),
                rateBoth=stats((selector>0).all(1).astype(float)),
                rawBoth=(selector[idx]>0).all(1).sum(0).tolist(),gapA=stats(selector[:,0]),gapB=stats(selector[:,1]),
                targetWins=answer[idx,j].sum((0,1)).tolist(),lostOld=(~stable[idx,j]).sum((0,1)).tolist(),
                gapZero=rms(margins[:,j],idx),gapError=rms((selector-hat).mean(1),idx),
                gapGain=delta(selector.mean(1),(selector-hat).mean(1),idx),
                strictBoth=int(success[idx].sum()))
    np.savez(J/'address.npz',train=train,increment=act,pred=first,advantage=gap,predAdvantage=p,old=stable,new=answer)
    write(J/'address.json',out)
    for key in ['hold','pass','match']:
        s=out[key];print(key,s['posRate'],s['trainGain'],s['newTeachers'],s['rmse'],s['zero'])
        for c in ['latin','common']:
            a=s[c];print(c,np.round(a['gap'],5),a['rawBoth'],a['targetWins'],np.round(a['gapGain'],6))
if __name__=='__main__':evaluate()
