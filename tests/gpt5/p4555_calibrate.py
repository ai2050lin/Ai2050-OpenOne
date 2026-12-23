"""Exploratory dose curves. Paired sign tests vs quantitative restoration, separate from correctness."""
from p4555_base import *
from p4555_dose import STEPS
def run(d,store):
    z=field('dose');v=z['score'][...,:11].astype(float)
    u=center(v);x=u[:,:,:,0]-u[:,:,:,1];mean=x.mean(axis=1)
    loss=sq(mean-mean[:,:,:1]);sep=sq(x-x[:,:,:,:1]);top=classify(v)
    ix=panel();i,n,_=ix['idx'];m=2*n
    data=[('list',ix['recs'][i:i+n],slice(0,m),2),('solo',read(D/'balanced/local/input.json')['items'],slice(m,None),1)]
    estim=[];behavior=[];tests=[]
    for cohort,items,sl,r in data:
        a=len(items);color=np.array([u['same']for u in items])
        truth=top[sl].reshape(a,r,2,2,2,8)==np.array([s['gold'] for s in items])[:,None,None,None,:,None]
        for group0,b in [('all',np.ones(a,dtype=bool)),('same',color),('diff',~color)]:
            vs=[p for j,p in enumerate(items)if b[j]];agg=group49(vs)
            tag=dict(panel=cohort,group=group0,**meta49(vs))
            ab=truth[b,...,0];cut=truth[b,...,1];broken=ab&~cut
            ok=ab.all((1,2,3,4));passed=[p for u,p in enumerate(vs)if ok[u]]
            for dose,k in [(0.125,2),(0.25,4),(1.,6)]:
                s=truth[b,...,k];w=truth[b,...,k+1]
                behavior.append(dict(**tag,dose=dose,total=int(ab.size),natural=int(ab.sum()),perfect=int(ok.sum()),
                    perfectFamilies=meta49(passed)['families'],broken=int(broken.sum()),matchedBack=int((broken&s).sum()),
                    reverseBack=int((broken&w).sum()),matchedLost=int((ab&~s).sum()),reverseLost=int((ab&~w).sum()),
                    matchedHit=int(s.sum()),reverseHit=int(w.sum()),cutHit=int(cut.sum())))
                for receiver,mask in [('both',slice(0,2)),('common',slice(0,1)),('scientific',slice(1,2))]:
                    err=loss[sl].reshape(a,r,2,8)[b,:,mask]
                    clean=sq(mean[sl,...,0,:]).reshape(a,r,2)[b,:,mask]
                    de=err[...,1];ma=err[...,k];rev=err[...,k+1];sign=score49(rev-ma)
                    def avg(y):return y.mean((1,2))
                    estim.append(add(dict(**tag,dose=dose,receiver=receiver),agg,
                        dict(W=avg(sign),good=avg(score49(de-ma)),uniform=(sign==1).all((1,2))),
                        dict(G=(avg(de-ma),avg(de)),gap=(avg(rev-ma),avg(de)),damage=(avg(de),avg(clean)))))
            if cohort=='solo':
                sim=z['sim'][m:][b,:,0].astype(float);h=score49(sep[m:][b,1,:,5]-sep[m:][b,1,:,4])
                for j,k in enumerate(STEPS):
                    for rec in range(2):
                        gold=h[:,rec]
                        def acc(q):return .5+np.sign(sim[:,q])*(gold-.5)
                        tests.append(add(dict(**tag,hs=k,receiver=rec),agg,dict(cos=sim[:,j],positive=score49(sim[:,j]),
                             accuracy=acc(j),always=gold,vsAlways=acc(j)-gold,vsEmb=acc(j)-acc(0)),{}))
    for filename,tab in [('estimate',estim),('behavior',behavior),('prediction',tests)]:
        check41(d,filename+'.csv',tab,store)
    pack(d,'loss.npz',dict(loss=loss,frame=sep,top=top),store)
if __name__=='__main__':
    spec=dict(SPEC,report="List 109 (both scientific forms), solo 289 (two prefixes). Average centered A-B across orders or prefixes before squared error, then average recipient forms and list variants within pair. Equal genera, 4000 family resamples. For prediction on solo score second prefix only, use first prefix cross-form cosine sign vs quarter dose outcome. Contrast ties split. Uniform=all receiver and register directions prefer matched. Raw behavior retains every question, perfect across all 16 or 8. No pooling between panels.")
    calc(protocol('calibrate',spec,['calibrate','dose','engine','survey'],['dose','balanced','effects']),run)
