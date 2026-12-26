from p4622_base import *
from scipy.stats import rankdata
def rate(x):return ci(x.reshape(51,-1).mean(1),test)
def metric(x,labels):
    e=x>0;n=count(labels)
    auc=(rankdata(x.flatten())[labels.flatten()].sum()-n*(n+1)/2)/(n*(e.size-n)) if 0<n<e.size else None
    return dict(auc=float(auc) if auc is not None else None,tp=count(e&labels),fp=count(e&~labels),miss=count(~e&labels),n=n)
def risk(b,y,d):
    # b previous colour logit, y target of validation after real edit, d predicted delta
    j=b.argmax(-1)[...,None]
    runner=np.argsort(-b,axis=-1)[...,1:2]
    col=np.arange(11)
    mask=col==j;newcol=new[test,None,None,None]
    a=np.where(mask,-np.inf,b-np.take_along_axis(b,j,-1))
    v=a+d-np.take_along_axis(d,j,-1)
    top=v.argmax(-1);now=y.argmax(-1)
    events=(now!=j[...,0]);pred=(v.max(-1)>0)
    pick=np.where(pred,top,j[...,0])
    scores=dict(gap=np.broadcast_to(a.max(-1),events.shape),first=np.take_along_axis(v,runner,-1)[...,0],two=np.where((col==runner)|(col==newcol),v,-np.inf).max(-1),full=v.max(-1))
    return {**{k:metric(s,events)for k,s in scores.items()},'joint':count(pred&events&(pick==now)),'correct':count(pick==now),'different':count((now!=runner[...,0])&events)}
def record(x,b,ids):
    # x [51,2,n,13], b [51,n,13]
    def choose(a):return np.where(ids[:,None]%12<8,a[...,:11].argmax(-1),11+a[...,11:].argmax(-1))
    pred=choose(x);clean=choose(b[:,None]);good=(clean[:,0,:4]==g[test,None]).all(1)
    h=pred!=clean;goal=[]
    for r in range(2):
        jj=[r,r+2];goal.append((pred[:,r][:,jj]==new[test,None]).all(-1))
        h[:,r,jj]=False
    learn=np.stack(goal,1)
    local=learn&~h[:,:,:12].any(2)
    ext=h[:,:,12:];passed=learn&~h.any(2)
    dc=x[:,:,:12]-b[:,None,:12]
    maxD=[]
    for r in range(2):
        mx=[]
        for a in [dc[:,r,[r^1,(r^1)+2,4,5,6,7],:11],dc[:,r,8:12,11:]]:
            mx.append(abs(a-a.mean(-1,keepdims=True)).max((1,2)))
        maxD.append(np.maximum(*mx))
    drift=np.stack(maxD,1)
    tab=dict(eligible=count(good),eligibleHit=count(learn[good]),learn=count(learn),local=count(local),harm=count(h[:,:,:12]),
        external=count(ext),parts=[count(ext&((ids[:,None,12:]%12//4)==i))for i in range(3)],total=count(passed),eligibleTotal=count(passed[good]),
        localBoth=test[local.all(1)].tolist(),both=test[passed.all(1)].tolist(),strict=count((passed&(drift<=.25)).all(1)))
    return tab,dict(learn=learn,local=local,ext=ext,passed=passed,clean=clean,pred=pred,drift=drift)
def main():
    check_write(U,1<<23)
    d=valid('test1');pf=valid('predict1')/'pred.npz'
    assert sha(pf)==read(d/'audit.json')['forecast']
    assert read(d/'plan.json')['start']>read(pf.parent/'plan.json')['start']
    f=np.load(pf);r=np.load(d/'test.npz');ids=r['ids']
    assert np.array_equal(ids[:,12:],f['q'])
    q10=np.load(C/'verify1/q10.npz')
    b=r['base'][ids];y=r['score'];a=np.stack([y[:,:,:36],y[:,:,36:72]])
    old=np.stack([q10['score'][0,:,:,:12],y[:,:,72:]])
    prior=np.load(L/'adapter.npz')['goal']
    uniform=np.repeat(b[:,None],2,axis=1)
    for i in range(51):
        for j in range(2):uniform[i,j,ids[i]%12<8,new[test[i]]]+=prior[i]
    report={};out={}
    for m,k in enumerate(['base','protected','uniform']):
        tab,st=record(a[m] if m<2 else uniform,b,ids)
        report[k]=tab
        if m==2:continue
        tab['norm']=float(f['nn'][m].mean())
        tab['q10'],ts=record(old[m],r['base'][612+ids[:,:12]],ids[:,:12])
        tab['bothQuestions']=test[(st['passed']&ts['passed']).all(1)].tolist()
        out.update({k+'_'+key:v for key,v in st.items()})
        ext=(ids[:,12:]%12<4)
        ix=12+np.stack([np.flatnonzero(t0)for t0 in ext])
        assert np.array_equal(f['ids'][:,4:],np.take_along_axis(ids,ix,axis=1))
        real=np.take_along_axis(a[m],ix[:,None,:,None],axis=2)[...,:11]
        true0=np.take_along_axis(b,ix[:,:,None],axis=1)[:,None,:,:11]
        five=f['y'][:,None,4:];du=f['du'][m,:,:,4:]
        # primary q5-only forecast is whether the q5 winner changes; event uses q11 winner.
        v=five+du
        first=five.argmax(-1)[...,None];runner=np.argsort(-five,axis=-1)[...,1:2]
        gap=five-np.take_along_axis(five,first,-1)
        v=np.where(np.arange(11)==first,-np.inf,v-np.take_along_axis(v,first,-1))
        peak=real.argmax(-1);before=true0.argmax(-1)
        h=peak!=before
        scores=dict(gap=np.broadcast_to(np.take_along_axis(gap,runner,-1)[...,0],h.shape),first=np.take_along_axis(v,runner,-1)[...,0],
          two=np.where((np.arange(11)==runner)|(np.arange(11)==new[test,None,None,None]),v,-np.inf).max(-1),full=v.max(-1))
        tab['warning']={kk:metric(val,h)for kk,val in scores.items()}
        tab['sameTop']=count(first[:,0,:,0]==before[:,0])
        tab['rightColor']=count((scores['full']>0)&h&(v.argmax(-1)==peak))
        tab['withBase']=risk(true0,real,du)
        assert tab['parts'][0]==count(h)
        out.update({k+'_real':h,**{k+'_warn_'+key:val for key,val in scores.items()}})
    ha=out['base_ext'];hb=out['protected_ext']
    report['delta']=dict(target=rate(out['protected_learn']*1.-out['base_learn']),harm=rate(hb*1.-ha),saved=count(ha&~hb),introduced=count(hb&~ha),
        norm=float(abs(f['nn'][1]/f['nn'][0]-1).max()),lost=count(out['base_learn']&~out['protected_learn']),recovered=count(out['protected_learn']&~out['base_learn']))
    np.savez(U/'results.npz',**out);write(U/'assessment.json',report)
    for k,u in report.items():print(k,u)
if __name__=='__main__':main()
