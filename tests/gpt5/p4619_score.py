from p4619_solve import *
def evalpred(v,p):
    table={}
    mask=(np.eye(11)[new[test]]+np.eye(11)[g[test]]).astype(bool)[:,None,None,:]
    def rival(a):return np.where(mask,-np.inf,a).argmax(-1)
    def wins(a):return a.argmax(-1)==rival(a)
    true=v[:,:,:,0,:];winner=rival(true);event=wins(true)
    delta=v[:,:,:,1:,:]
    flags=np.abs(delta).max(-1)>.25
    for j,tag in enumerate(['prior','lex','embed','hs8','hs19']):
        b=p[j,...,0,:];q=p[j,...,1:,:]
        ok=(rival(b)==winner);ev=wins(b)
        f=abs(q).max(-1)>.25
        diff=((q-delta)**2).mean((1,2,3,4))
        hit=ok.mean((1,2))
        energy=diff
        residual=delta-delta.mean(1,keepdims=True)
        noise=q-q.mean(1,keepdims=True)-residual
        res=dict(top=int(ok.sum()),third=int(event.sum()),rivals=np.bincount(winner.ravel(),minlength=11).tolist(),
            trueThird=int((event&ev).sum()),predThird=int(ev.sum()),bothRight=int((event&ev&ok).sum()),onThird=int((event&ok).sum()),
            topCI=ci(hit,test),rms=float(np.sqrt(summary(energy,test))),parts=np.sqrt(summary(((q-delta)**2).mean((1,2,4)),test)).tolist(),
            swapRMS=float(np.sqrt(summary((noise**2).mean((1,2,3,4)),test))),swapZero=float(np.sqrt(summary((residual**2).mean((1,2,3,4)),test))),
            over=int(flags.sum()),predictOver=int(f.sum()),tpOver=int((flags&f).sum()),zero=float(np.sqrt(summary((delta**2).mean((1,2,3,4)),test))))
        if j==0:ph,pe=hit,energy
        if j==1:lh,le=hit,energy
        if j>=2:
            res.update(dPrior=ci(hit-ph,test),dLex=ci(hit-lh,test),lowerMSEprior=ci(pe-energy,test),lowerMSElex=ci(le-energy,test))
        table[tag]=res
        print(tag,res['top'],res['third'],res['onThird'],res['predThird'],res['trueThird'],np.round([res['rms'],res['swapRMS'],res['swapZero']],4))
    return table
def main():
    check_write(N,1<<25)
    d=verified19('repair1');audit=read(d/'audit.json')
    assert audit['solver']==sha(N/'solver.json')
    y=np.load(d/'scores.npy').astype(float);b=y[0];a=y[1:].reshape(4,2,len(test),16,11).transpose(0,2,1,3,4)
    v=outcomes(a[0,:,:,8:],b[:,8:]);p=np.load(N/'predict.npz')['pred']
    write(N/'prediction.json',evalpred(v,p))
    v5=np.load(N/'predict.npz')['train'];write(N/'old.json',evalpred(v5,p))
    uni=b+np.eye(11)[new[test],None,:]*np.load(L/'adapter.npz')['goal'][:,None,None]
    a=np.concatenate([a,np.repeat(uni[None,:,None],2,2)],0)
    def orient(y):
        return np.stack([y[:,r][:,[i^r for i in range(16)]]for r in range(2)],1)
    def shift(y):
        return y[np.arange(len(test)),...,new[test]]-y[np.arange(len(test)),...,g[test]]
    rot=orient(np.broadcast_to(b[:,None],a[0].shape))
    natural=(b[:,[0,1,2,3,8,9,10,11]].argmax(-1)==g[test,None]).all(-1)
    print('pass',natural.sum())
    write(N/'natural.json',dict(passIds=test[natural].tolist()))
    report={};panel=[];x=np.load(N/'solver.npz')
    for z,tag in enumerate(['joint','two','eleven','double','uniform']):
        yy=orient(a[z])
        hit=yy.argmax(-1)==new[test,None,None];safe=yy.argmax(-1)==rot.argmax(-1)
        teach=hit[:,:,[0,2]].all(-1);ask=hit[:,:,[8,10]].all(-1)
        known=[1,3,4,5,6,7];held=[9,11,12,13,14,15]
        passed=safe[:,:,known+held].all(-1)
        ok=teach&ask&passed
        drift=abs(center(yy-rot)).max(-1)
        peak=drift[:,:,known+held].max(-1)
        delta=shift(yy)-shift(rot)
        margin=delta[:,:,10]-delta[:,:,11]
        share=np.mean(np.asarray(audit['common'])[:,z-1])if z in [1,2,3]else None
        T=margin.mean(1)/2;M=(margin[:,0]-margin[:,1])/4
        assert np.array_equal(T>abs(M),(margin>0).all(1))
        print(tag,'train/ask/keep/success/two',teach.sum(),ask.sum(),passed.sum(),ok.sum(),ok.all(1).sum())
        report[tag]={}
        for name,sel in [('all',np.ones(len(test),bool)),('eligible',natural)]:
            def c(a):return int(a[sel].sum())
            def m(a):return float(a[sel].mean())
            def high(a):return float(a[sel].max())
            row=dict(n=c(sel),teach=c(teach),ask=c(ask),keep=c(passed),bothNames=c(teach&ask),joint=c(ok),two=c(ok.all(1)),tight=c((ok&(peak<=.25)).all(1)),
                ids=test[sel&ok.all(1)].tolist(),keepSrc=c(safe[:,:,known].all(-1)),keepQ6=c(safe[:,:,held].all(-1)),
                hurt=c(~safe[:,:,held]),neighbor=c(~safe[:,:,[9,11]]),leaf=c(~safe[:,:,12:]),srcMax=high(drift[:,:,known]),peak=m(peak),
                relative=c(T>abs(M)),gain=m(delta[:,:,[8,10]]),srcGain=m(delta[:,:,[0,2]]),qCommonRms=float(np.sqrt(m((center(yy-rot)[:,:,held].mean(1))**2))),
                diffRms=float(np.sqrt(m(((center(yy-rot)[:,0,held]-center(yy-rot)[:,1,held])/2)**2))),
                third=c((~hit[:,:,[8,10]])&(shift(yy)[:,:,[8,10]]>0)))
            if z in [1,2,3]:
                row.update(common=m(np.array(audit['common'])[:,z-1]),budget=m(x['radius'][z-1]),
                    srcRMS=float(np.sqrt(m(center(x['pred'][z-1]-yy[:,:,[0,2]])**2))))
            report[tag][name]=row
        panel.append(yy)
    write(N/'protection.json',report)
    np.savez(N/'panel.npz',base=rot,edited=panel,target=new[test],gold=g[test],eligible=natural,forecast=p,truth=v)
if __name__=='__main__':main()
