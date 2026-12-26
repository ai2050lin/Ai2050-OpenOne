from p4635_predict import *
def gauge(a):return a[...,10]-a[...,9]
def center(a):return a-a.mean(-1,keepdims=True)
def run():
    check_write(J,2<<30)
    doc=read(J/'design.json');rr=doc['rows'];lock=read(J/'lock.json')
    for k,h in lock['files'].items():assert sha(ROOT/k)==h
    tr=lock['train'];ts=lock['test'];T=len(ts)
    q=done('test1');g=done('grad2')
    la=read(q/'audit.json');assert la['frozen']==sha(J/'lock.json')
    assert ts==la['ix']==read(g/'audit.json')['ix']
    assert lock['time']<read(g/'plan.json')['start']
    f=np.array([rr[i]['group']for i in ts]);id0=np.array([rr[i]['id']for i in ts]);gold=np.array([rr[i]['gold']for i in ts])
    uid,inv=np.unique(id0,return_inverse=True)
    fam=np.array([f[inv==i][0]for i in range(len(uid))])
    W=np.array([(inv==i)/(inv==i).sum()for i in range(len(uid))])
    def agg(x):return cluster(fam,W@np.asarray(x).reshape(T,-1).mean(1))
    def avg(x):return ci(agg(x))
    def gain(a,b,alpha=.05):return interval(agg(b)-agg(a),agg(b),alpha)
    def rms(z):return float(agg(z*z).mean()**.5)
    y=np.load(q/'y.npy').astype(float)
    arms={k:v for k,v in zip(la['arms'],y)}
    c=pack(y);dy=gauge(c[:,1:]);h=dy[:,4:6];base=gauge(y[0])
    pred=np.load(J/'forecast.npz')
    est={k:(gauge(v[ts,1:])if v.ndim==3 else v[ts])for k,v in pred.items()}
    z0=est['mean'][:,4:]
    info=dict(names=T,objects=len(uid),families=len(set(f)),all=len(rr),good=int(sum(y[0].argmax(-1)==gold)),natural=avg(y[0].argmax(-1)==gold),D=avg(h),I=avg(h-dy[:,:2]-dy[:,2:4]),arms=la['arms'])
    sub=np.where([rr[i]['form']==1 for i in ts])[0];info['sub']=len(sub)
    out=dict(summary=info,methods={})
    true=y[5:7].transpose(1,0,2);top=true.argmax(-1);nat=y[0].argmax(-1)
    info['changed']=int((top!=nat[:,None]).sum());info['correct']=int((top==gold[:,None]).sum())
    info['changes']=avg(top!=nat[:,None]);info['third']=avg(top<9);info['preThird']=avg(nat<9)
    info['newRepeat']=avg(top==nat[:,None])
    for k,v in est.items():
        b=v[:,4:];err=(b-h)**2
        row=dict(rms=rms(b-h),gain=gain(err,(z0-h)**2,.05/3),sign=avg(b*h>0),signcount=int(sum((b*h>0).ravel())),per=[gain((v[:,j:j+2]-dy[:,j:j+2])**2,(est['mean'][:,j:j+2]-dy[:,j:j+2])**2)for j in (0,2,4)],rmse=[rms(v[:,j:j+2]-dy[:,j:j+2])for j in (0,2,4)])
        if pred[k].ndim==3:
            pn=pred[k][ts,0];py=pn[:,None]+pred[k][ts,5:7]
            pc=py.argmax(-1)
            flip=pc!=pn.argmax(-1)[:,None];hit=top!=nat[:,None]
            row.update(pre=avg(pn.argmax(-1)==nat),post=avg(pc==top),third=avg(py[:,:,:9].argmax(-1)==true[:,:,:9].argmax(-1)),flips=[int(w.sum())for w in [hit&flip,flip&~hit,hit&~flip]],fullRMS=rms(center(py-true)),changeRMS=rms(center(pred[k][ts,5:7]-c[:,5:7])))
        out['methods'][k]=row
    out['vs']={k:gain((est['gradJet'][:,4:]-h)**2,(v[:,4:]-h)**2,.05/3)for k,v in est.items()if k!='gradJet'}
    G=np.load(g/'grad.npy');pg=np.load(J/'ghat.npy')[ts]
    ids=(np.array(ts)[:,None]*2+np.arange(2)).ravel()
    jet=np.load(J/'early1/jet.npy',mmap_mode='r')[:,ids]
    local=np.load(J/'early1/local.npy',mmap_mode='r')[:,ids]
    actual=np.load(q/'d.npy',mmap_mode='r')
    def dot(a,v):return np.einsum('ntd,anrtd->nar',a,v.reshape(3,T,2,11,-1),dtype='d').reshape(T,6)
    full=dot(G,actual);forward=dot(G,jet);back=dot(pg,actual);p0=dot(pg,jet)
    assert abs(p0-est['gradJet']).max()<1e-5
    out['oracle']={}
    for k,v in [('both',full),('trueGradient',forward),('trueState',back),('trueGradLocal',dot(G,local)),('forecast',p0)]:
        out['oracle'][k]=dict(rms=[rms(v[:,j:j+2]-dy[:,j:j+2])for j in (0,2,4)],gain=gain((v[:,4:]-h)**2,(z0-h)**2),sign=avg(v[:,4:]*h>0))
    # error order: predict gradient -> propagate name -> evaluate downstream
    terms=np.stack([forward-p0,full-forward,dy-full])[:,:,4:]
    alt=np.stack([full-back,back-p0,dy-full])[:,:,4:]
    def decomp(t):
        v=t.sum(0);assert abs(v-h+p0[:,4:]).max()<1e-6
        return dict(rms=[rms(a)for a in t],signedShares=[interval(agg(a*v),agg(v*v))for a in t])
    out['error']=dict(forwardLast=decomp(terms),backLast=decomp(alt))
    out['gradcos']=avg((flat(G)*flat(pg)).sum(-1))
    split=np.load(g/'split.npy')
    out['split']={k:[float(agg(v).mean())for v in split[:,:,j]]for j,k in enumerate(read(g/'audit.json')['measures'])}
    out['split']['maxerr']=max(read(g/'audit.json')['err'])
    out['gradshare']=interval(agg((G[:,0]**2).sum(1)),agg((G**2).sum((1,2))))
    for j in range(3):
        ah=actual[j].reshape(T,2,-1);u=jet[j].reshape(T,2,-1);b0=local[j].reshape(T,2,-1)
        err=lambda w:((w-ah)**2).sum(-1)
        out['early'+str(j)]=dict(gain=gain(err(u),err(b0)),vsZero=gain(err(u),err(0)))
    def delta(k):return np.stack([gauge(arms[k+str(j)])-base for j in [0,1]],1)
    E=delta('ablate')-h;ctrl=delta('control')-h
    out['cut']=dict(real=rms(E),wrong=rms(ctrl),pred=rms(delta('predcut')-h),gap=avg(abs(E)-abs(ctrl)),full=rms(h),proj=avg((E*full[:,4:])<0),roll=rms(delta('roll')),jet=rms(delta('jet')-h),jetGain=gain((delta('jet')-h)**2,(z0-h)**2))
    u=gauge(arms['common'])-base;r=delta('residual');I=h-u[:,None]-r
    out['common']=dict(mean=avg(u),meanR=avg(r),rms=rms(u),resRMS=rms(r),nonlinear=rms(I),nonlinearAvg=avg(I),joint=rms(h),gain=gain((h-u[:,None])**2,h*h),resgain=gain((h-r)**2,h*h),sumgain=gain(I*I,h*h),paircorr=float(np.corrcoef(h.T)[0,1]))
    v=actual[2].reshape(T,2,-1);G2=(G**2).sum((1,2))
    out['common']['stateShare']=interval(agg((v.mean(1)**2).sum(1)),agg((v**2).sum(2)))
    out['cut']['projectedEnergy']=interval(agg(full[:,4:]**2/G2[:,None].clip(1e-20)),agg((v**2).sum(-1)))
    np.savez(J/'decomp.npz',dy=dy,oracle=full,trueGrad=forward,trueDelta=back,terms=terms,common=u,res=r,cut=E,control=ctrl)
    write(J/'summary.json',out)
    binding(doc)

def binding(doc):
    rr=doc['rows'];n=len(rr);ix=np.array(doc['pairs'])
    assert all(rr[i]['id']==rr[i+1]['id']for i in ix.ravel())
    y=np.empty((n,7,11));gr=np.empty((n,11,5120),dtype='f')
    for stage,grad in [('fit1','grad1'),('test1','grad2')]:
        ii=read(J/stage/'audit.json')['ix'];y[ii]=pack(np.load(J/stage/'y.npy'))
        gr[ii]=np.load(J/grad/'grad.npy')
    f=np.array([rr[i]['group']for i in ix[:,0]])
    gen=np.array([rr[i]['genus']for i in ix[:,0]])
    gold=np.array([o['gold']for o in rr])
    assert (gold[ix[:,0]]==gold[ix[:,1]]).all()
    valid=(y[:,0].argmax(-1)==gold)
    good=(valid[ix]&valid[ix+1]).all(1)
    def sub(v,m,alpha=.05):
        if not m.any():return [0,0,0,None]
        g,h=gen[m],f[m]
        ff=[h[g==i][0]for i in sorted(set(g))]
        return [int(m.sum()),len(set(g)),len(set(h)),ci34(ff,cluster(g,v[m]),alpha)]
    def compare(z):return contrast(z[ix],z[ix+1])
    w=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in rr]).toarray()
    char=compare(w);L=np.array([o['n']for o in rr])
    tie=(abs(char)<1.e-10)&((abs(L[ix]-L[ix[:,::-1]+1])-abs(L[ix]-L[ix+1])).sum(-1)==0)
    allp=np.ones(len(ix),bool)
    unseen=np.array([not rr[i]['train']for i in ix[:,0]])
    xx=np.load(J/'early1/feature.npz')
    pool={'char':w,'x0':xx['x0'],'x8':xx['x8'],'x14':xx['x14'],'grad':gr,'raw':center(y[:,0]),'functional':center(y[:,1:]),'GR':center(y[:,5:7]),'G':center(y[:,1:3]),'R':center(y[:,3:5]),'common':center(y[:,5:7].mean(1)),'residual':center(y[:,5]-y[:,6])}
    out={}
    for k,z in pool.items():
        v=compare(z)
        out[k]=dict(all=sub(v,allp,.05/3 if k=='functional'else .05),good=sub(v,good),test=sub(v,unseen),ties=sub(v,tie),vsChar=sub(v-char,allp),positive=int((v>0).sum()),per=v.tolist())
    write(J/'identity.json',out)
if __name__=='__main__':run()
