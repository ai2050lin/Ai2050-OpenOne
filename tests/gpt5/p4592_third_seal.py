from p4592_completion import *
def third_mat(stage):
    d=verify92(stage)
    plan=jsonread(d.parent/'offline_plan.json')['design'];check(D/'third.md',plan['designPlan']);check(D/'thirdPanel.json',plan['anchors'])
    q=np.load(d/'cases.npy');s=np.load(d/'scores.npz')
    z=np.full((96,6,6,11),np.nan);g,j,_,a,b0,rec,k,v=q.T
    actual=np.stack([donors(x,y) for x,y in zip(g,j)])
    need(np.array_equal(k,actual[np.arange(len(k)),a])and np.array_equal(v,actual[np.arange(len(v)),b0]),'anchor alignment')
    z[2*g+j,a,b0]=s['y']
    natural=s['full'][(6*np.arange(48)[:,None]+np.arange(2)).ravel()].astype(float)
    need(np.max(abs(natural-z[:,0,0]))<.0002,'anchor replay')
    need(np.isnan(z).sum()==96*11*(9 if stage=='third1'else 26),'anchor shape')
    return cent(z),cent(natural)
def blind(z,base,dev):
    two=z.copy();two[:,2:,2:]=np.nan
    need(np.isnan(z[:,3:,3:]).all(),'unseen')
    out=controls(z,3,base)
    out['form2']=controls(two,2,base)['form'][:,1:,1:]
    info={}
    for n,r,k in [(2,1,'two'),(3,1,'one'),(3,2,'low')]:
        lam,loss=select(dev,n,r)
        pred=estimate(two if n==2 else z,n,lam,r)
        out[k]=pred[:,3-n:,3-n:];info[k]=[lam,loss]
    need(all(v.shape==(96,3,3,11)and np.isfinite(v).all()for v in out.values()),'shape')
    return out,info
def seal():
    guard();need(not (D/'thirdSeal.json').exists()and not (D/'last1').exists(),'frozen')
    z,nat=third_mat('third1')
    out,detail=blind(z,nat,cent(tables('dev')[0]))
    np.savez(D/'thirdPred.npz',**out)
    save(D/'thirdSeal.json',dict(time=clock(),pred=sha(D/'thirdPred.npz'),code=sha(Path(__file__)),protocol=sha(D/'third.md'),parent=sha(D/'third1/local/index.json'),selection=detail))
    print(detail,sha(D/'thirdSeal.json'))
if __name__=='__main__':seal()
