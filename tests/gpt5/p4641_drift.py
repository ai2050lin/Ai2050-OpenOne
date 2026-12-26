from p4641_path import *
def main():
    check_write(Z,1<<26)
    tape=np.load(valid41('probe1')/'tape.npz')
    steps=[np.load(valid41('step'+str(j))/'step.npz')for j in [1,2,3]]
    case=read(L/'guard.json')['cases'];pp=read(L/'update1/info.json')['panel']
    families=np.array([readrows['group'] for readrows in read(L/'design.json')['rows']])
    ff=np.array([families[i]for i,j,e in pp])
    ok=np.array([z['ok7']for z in read(Z/'guard.json')['cases']])
    true=np.stack([contrastW(s['y'])for s in steps])
    raw=np.load(Z/'reload1/scores.npy')[:,5,[0,4,1,5,2,6,3,7],:11]
    err=float(abs(raw-steps[-1]['y']).max())
    assert err<.002,err
    leader=tape['old'].argmax(-1)[:,4:]
    quarter=tape['q'].argmax(-1)[:,4:]
    first=(quarter!=leader).any(1)
    def crossing(answers):
        events=(lead(answers)[:,:,4:]!=leader[None]).any(2)
        return np.where(first,1,np.where(events.any(0),2+events.argmax(0),5))
    actual=crossing(true);result=dict(replay=err,first=actual.tolist(),gradient={},cases={})
    pred={k:tape[k]for k in ['fixed','linear','quad','secant']}
    x=np.load(L/'update1/adapters.npz')['X'].reshape(42,8,22,-1).astype(float)
    C=x@x.transpose(0,1,3,2)
    def dot(a,b):return ((a.astype(float)@b.astype(float).transpose(0,1,3,2))*C).sum((-1,-2))
    def norm(x):return np.sqrt(dot(x,x).clip(0))
    b0,b1=tape['b0'],tape['b1']
    drift=[];predicted=[];frozen=[];distance=[]
    for j,step in enumerate(steps):
        b=step['b'];estimate=b1+(1+j)*(b1-b0)
        denom=norm(b0).clip(1.e-12)
        drift.append(norm(b-b0)/denom)
        predicted.append(norm(b-estimate)/denom);frozen.append(norm(b-b1)/denom)
        distance.append(1-dot(b,b0)/(norm(b)*denom).clip(1.e-16))
    np.savez(Z/'drift.npz',actual=actual,ok=ok,ff=ff,drift=drift,predicted=predicted,frozen=frozen,distance=distance,**{k:crossing(v)for k,v in pred.items()})
    for key,m in dict(all=np.ones_like(ok),eligible=ok).items():
        active=m&~first;late=active&(actual!=5)
        out=dict(n=int(sum(m)),families=len(set(ff[m])),bins=np.bincount(actual[m],minlength=6).tolist(),forecasts={})
        for k,a in pred.items():
            q=crossing(a)
            out['forecasts'][k]=dict(exact=int(sum((q==actual)&late)),detect=int(sum(late&(q!=5))),fp=int(sum(active&(actual==5)&(q!=5))),bins=np.bincount(q[active],minlength=6).tolist(),rms=np.mean((a[:,m,4:]-true[:,m,4:])**2,axis=(1,2,3))**.5)
            out['forecasts'][k]['rms']=out['forecasts'][k]['rms'].tolist()
        def pooled(vals):return cluster(ff[m],np.array(vals)[:,m].mean(-1).T)
        h=pooled(predicted);f=pooled(frozen)
        result['gradient'][key]=dict(drift=pooled(drift).mean(0).tolist(),cos=(1-pooled(distance).mean(0)).tolist(),linear=h.mean(0).tolist(),fixed=f.mean(0).tolist(),gain=[interval(b-a,b)for a,b in zip(h.T,f.T)])
        result['cases'][key]=out
    write(Z/'drift.json',result)
    print(result['cases']['eligible'])
if __name__=='__main__':main()

