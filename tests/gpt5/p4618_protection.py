from p4618_score import *
import csv
def main():
    check_write(L,1<<25)
    d=verified18('edit1')
    f=np.load(L/'adapter.npz');tags=f['methods'].tolist()+['uniform']
    assert read(d/'check.json')['sha']==sha(L/'adapter.npz')
    y=np.load(d/'scores.npy').astype(float)
    b=y[0];a=y[1:].reshape(5,2,len(test),12,11).transpose(0,2,1,3,4)
    shift=np.eye(11)[new[test]]*f['goal'][:,None]
    a=np.concatenate([a,np.repeat((b+shift[:,None,:])[:,None],2,1)[None]],axis=0)
    report={};records=[]
    def align(x):
        return np.stack([x[:,r,[r^j for j in range(12)]]for r in (0,1)],1)
    def margin(v):
        return v[np.arange(len(test)),...,new[test]]-v[np.arange(len(test)),...,g[test]]
    for j,tag in enumerate(tags):
        out=report[tag]={}
        x=a[j];win=x.argmax(-1)
        hit=align(win==new[test,None,None]);unmoved=align(win==b.argmax(-1)[:,None,:])
        gain=align(margin(x)-margin(b)[:,None,:])
        train=hit[:,:,[0,2]].all(-1)
        request=hit[:,:,[4,6]].all(-1)
        safe=unmoved[:,:,[1,3,5,7]].all(-1)
        leaf=unmoved[:,:,8:].all(-1)
        prot=[1,3,5,7,8,9,10,11]
        peak=align(abs(center(x-b[:,None,:])).max(-1))[:,:,prot].max(-1)
        success=train&request&safe&leaf
        raw=(gain[:,:,6]-gain[:,:,7])
        absup=(gain[:,:,6]>0)
        cand=(raw>0).all(1)
        if tag!='uniform':
            ip=f['coeff'][j]@kernel[test]
            pred=align(np.concatenate([ip]*3,axis=-1))
            pd=pred[:,:,6]-pred[:,:,7]
            T=pd.mean(1)/2;M=(pd[:,0]-pd[:,1])/4
            assert np.array_equal(T>abs(M),(pd>0).all(1))
        else:
            T=M=np.zeros(len(test));pd=np.zeros_like(raw)
        for label,idx in strata.items():
            if label=='all':continue
            subset=np.isin(test,idx)
            def count(v):return int(v[subset].sum())
            def ave(v):return ci(v[subset],idx)
            out[label]=dict(n=len(idx),fit=count(train),rewrite=count(request),safe=count(safe),leaf=count(leaf),
              success=count(success),two=count(success.all(1)),bothStrict=count((success&(peak<=.25)).all(1)),
              maxDev=ave(peak.mean(1)),Tgate=count(T>abs(M)),TgateHit=count((T>abs(M))&cand),trueWin=count(cand),
              bothUp=count(cand&absup.all(1)),trainGain=ave(gain[:,:,[0,2]].mean((1,2))),
              aliasGain=ave(gain[:,:,6].mean(1)),aliasNeighbor=ave(gain[:,:,7].mean(1)),aliasAdv=ave(raw.mean(1)),
              protectedAliasNonpos=count(cand&absup.all(1)&(gain[:,:,7]<=0).all(1)),
              answerErrors=count(~unmoved[:,:,prot]),alias= count(hit[:,:,6]),latin=count(hit[:,:,4]),wrongAlias=count(hit[:,:,7]),
              newBoth=count((train&request).all(1)),dualColor=count((request&safe&leaf).all(1)),
              ids=test[success.all(1)].tolist())
            if j<5:out[label].update(norm=ave(f['norms'][j].mean(1)),common=ave(f['common'][j]))
        for i,t in enumerate(test):
            for r in range(2):
                records.append([t,tag,r,good[t],T[i],M[i],pd[i,r],raw[i,r],gain[i,r,6],gain[i,r,7],train[i,r],request[i,r],safe[i,r],leaf[i,r],peak[i,r],success[i,r]])
        print(tag,*[out['hold'][k]for k in ['fit','rewrite','safe','leaf','success','two','bothStrict','Tgate','TgateHit','trueWin','bothUp']],np.round([out['hold'][k][0]for k in ['trainGain','aliasGain','aliasNeighbor','aliasAdv','maxDev']],4))
    with open(L/'edits.csv','w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['pair','method','teach','originalOK','T_eff','M_eff','predGap','gap','aliasIncrease','neighborIncrease','sourceHit','rewriteHit','neighborPreserved','leavesPreserved','maxDrift','passed']);w.writerows(records)
    write(L/'protection.json',report)
if __name__=='__main__':main()