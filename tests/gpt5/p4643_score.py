from p4643_base import *
from p4642_score import cos,centre,ci0,effects,cnt
def assess(tag):
    check_write(W,1<<25)
    p=verified(tag[0]+'map1')
    plan=read(p/'plan.json');lock=read(p/'lock.json');opened=read(p/'open.json')
    for f,h in plan['scripts'].items():assert sha(W.parent.parent/f)==h,f
    for k,v in [(p/'lock.json',opened['lock']),(p/'forecast.npz',lock['hash']),(p/'fit.npy',lock['fit']),(p/'design.npz',opened['design'])]:assert sha(k)==v
    assert lock['time']<opened['time']
    a=np.load(p/'design.npz');tr=a['train'];te=a['test'];r=read(A/'panel.json')
    sl=read(p/'choice.json');g=np.array([r[i]['group']for i in sl['sl']])
    assert sl['sl']==read(A/'gextra1/choice.json')['sl'] and set(sl['sl'])<=set(tr)
    vals=cluster(g,abs(np.load(p/'derivatives.npy'))).mean(2)
    score=vals.mean(0);j=int(score.argmax());assert sl['pick']==j+20 and np.allclose(score,sl['sensitivity'])
    vote=(score*len(vals)-vals).argmax(1)
    pred=np.load(p/'forecast.npz');y=np.load(p/'test.npy').astype(float)
    F=np.asarray([r[i]['group'] for i in te]);N=len(te);rows=np.arange(N)
    keep=np.isin(a['ii'],te);ii=np.searchsorted(te,a['ii'][keep]);jj=a['jj'][keep]
    assert np.all(np.diff(ii)>=0)
    L=np.bincount(ii);start=np.cumsum(L)-L
    def peak(v):return np.array([h+np.linalg.norm(v[h:h+l],axis=1).argmax()for h,l in zip(start,L)])
    def total(v):return np.add.reduceat(v,start,axis=0)
    def avg(v):return cluster(F,v).mean(0)
    b=centre(y[:N]);d=b[ii]-centre(y[N:]);pk=peak(d)
    b0=b.argmax(1);gold=np.array([r[i]['gold'] for i in te])
    kval=np.array([r[i][tag]['k']for i in te]);lens=L-kval
    top=np.argsort(-b,axis=1)[:,:2]
    def gap(u):return u[rows,top[:,0]]-u[rows,top[:,1]]
    def metric(base,end,actual,q):
        # One observation per ablation event, including all pieces if q=ii
        first=b0[q];z=base.argmax(1);truth=actual.argmax(1)
        flip=truth!=first;guess=end.argmax(1)
        return dict(events=len(q),flip=int(flip.sum()),correct=int((flip&(truth==guess)&(z==first)).sum()),false=int((~flip&(guess!=z)).sum()),given=int((flip&(truth==(end-base+b[q]).argmax(1))).sum()))
    def rel(x,t):return interval(cluster(F,t-x),cluster(F,t),.025)
    picked=np.argsort(-score)[:3]
    out=dict(layers=(20+picked).tolist(),sensitivity=score[picked].tolist(),loo=dict(Counter(str(i+20)for i in vote)),families=len(vals),pieces=len(ii),models={},rescue={},compose={},peakByWord={})
    for label,k in dict(all=rows>=0,even=rows%2==0,odd=rows%2==1).items():
        v=pk-start;out['peakByWord'][label]=[int(k.sum()),int(sum(k&(v==lens-1))),int(sum(k&(v==L-1)))]
    oldY=np.load(A/('qmap1/y.npy'if tag=='qwen'else'gextra1/y.npy'))
    expect=effects(oldY)[:,1:]
    assert max(abs(centre(oldY[:,0].astype(float))-b).ravel())<.002
    m=np.full((len(ii),4),-.75)
    m[jj==a['sel'][te][ii],:]+=.0
    m[start+L-1,0]=.75;m[start,1]=.75
    m[np.arange(len(ii))-start[ii]>=lens[ii],2]=.75
    for h,i in zip(start,te):m[h+np.array(r[i][tag]['random']),3]=.75
    def combine(key,u,v):
        h=total(m[:,:,None]*v[:,None,:]);stats=[]
        for c in range(4):
            base=metric(u,u+h[:,c],b+expect[:,c],rows)
            sq=lambda t:(t*t).sum(1)
            loss=sq(expect[:,c]-h[:,c]);zero=sq(expect[:,c])
            base.update(relative=rel(loss,zero),cos=ci34(F,cos(h[:,c],expect[:,c])))
            stats.append(base)
        out['compose'][key]=stats
    combine('actual',b,d);combine('uniform',b,(total(d)/L[:,None])[ii]);combine('zero',b,d*0)
    errors={}
    for name in ['mean','pos','char','h0','h8','h14','joint']:
        u=pred[name+'_b'][te];v=pred[name+'_d'][keep]
        p1=peak(v)
        if name=='joint':
            assert (jj[p1]==a['sel'][te]).all()
            combine('joint',u,v)
            np.savez(W/(tag+'_items.npz'),b=b,d=d,bhat=u,dhat=v,pk=pk,sel=p1,ii=ii,jj=jj)
        x=((u-b)**2).sum(1)/5
        z=total(((v-d)**2).sum(1)/5)/L
        errors[name]=(x,z)
        am=gap(v[pk]);at=gap(d[pk])
        rank=u.argmax(1);fl=metric(u[ii],u[ii]-v,b[ii]-d,ii)
        out['models'][name]=dict(start=int(sum(rank==b0)),gapRMS=float(np.sqrt(avg((gap(u)-gap(b))**2))),peak=int(sum(p1==pk)),where=ci34(F,p1==pk),strongSign=ci34(F,am*at>0),yellowWhite=ci34(F,(d[pk,10]-d[pk,9])*(v[pk,10]-v[pk,9])>0),cos=ci34(F,cos(d[pk],v[pk])),top4=int(np.sum((np.argsort(-u,axis=1)[:,:4]==b0[:,None]).any(1))),rms=np.sqrt(avg(np.stack([x,z],1))).tolist(),all=fl,selected=metric(u,u-v[p1],b-d[p1],rows),gain={})
    for name,z in out['models'].items():
        for ref in ('pos','char','h14','mean'):
            z['gain'][ref]=[rel(x,t)for x,t in zip(errors[name],errors[ref])]
    out['pass']=all(v[1]>0 for k in ('pos','h14')for v in out['models']['joint']['gain'][k])
    pos=np.searchsorted(te,a['donors'][:,:2]);i,j=pos.T;same=a['donors'][:,2].astype(bool)
    good=b0==gold;qualified=good&good[rows^1]
    res=centre(np.load(p/'rescue.npy').astype(float))
    assert np.max(abs(res[:,0]-b[i]))<.002
    hole=d[p1[i]];ab=(hole**2).sum(1)
    cost=((res-b[i,None,:])**2).sum(2)
    for key,take in dict(same=same,other=~same,eligible=same&qualified[i]&qualified[j],eligibleOther=~same&qualified[i]&qualified[j],matched=same&(L[i^1]==L[j])&(L[i^1]-1-(p1[i^1]-start[i^1])==L[j]-1-(p1[j]-start[j]))).items():
        f=F[i[take]];n=len(f)
        if not n:out['rescue'][key]=dict(n=0);continue
        def rate(x):
            xx=cluster(f,x[take]);yy=cluster(f,ab[take])
            if len(xx)<2:return [float(xx.mean()/yy.mean()),None,None]
            return interval(xx,yy)
        out['rescue'][key]=dict(n=n,species=len(set(i[take]//2)),families=len(set(f)),true=rate(ab-cost[:,1]),wrong=rate(ab-cost[:,2]),gain=rate(cost[:,2]-cost[:,1]),win=ci0(f,cost[take,1]<cost[take,2]),flips=cnt(((b[i]-hole).argmax(1)!=b0[i])[take]),damages=cnt((res[take].argmax(2)!=b0[i[take],None])))
    out['example']=[]
    for k in (178,179):
        h=slice(start[k],start[k]+L[k]);name=r[te[k]]['name']
        tok=Tokenizer.from_file(str((Q if tag=='qwen'else G)/'tokenizer.json'))
        pieces_=[tok.decode([r[te[k]][tag]['ids'][j]])for j in jj[h]]
        out['example'].append(dict(name=name,pieces=pieces_,real=(d[h,10]-d[h,9]).tolist(),forecast=(v[h,10]-v[h,9]).tolist(),base=float(b[k,10]-b[k,9]),guess=float(u[k,10]-u[k,9])))
    write(W/(tag+'.json'),out)
    print(tag,out['layers'],out['rescue']['eligible'],out['pass'])
if __name__=='__main__':assess(sys.argv[1])
