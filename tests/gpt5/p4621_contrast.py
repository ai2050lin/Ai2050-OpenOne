from p4621_local import *
def main():
    check_write(C,1<<23)
    d=ready('verify1')
    for f,h in read(C/'matched.json')['files'].items():assert sha(ROOT/f)==h
    assert read(d/'plan.json')['start']>read(C/'matched.json')['time']
    for f,h in read(d/'plan.json')['code21'].items():assert sha(C.parent.parent/f)==h
    a=np.load(d/'q10.npz');idx=a['indices'];x=a['score'];b=a['base'][idx];n=a['norm']
    H=np.load(C/'match.npz');K=np.load(C/'kernel1/bank.npz')['K'];W=H['W']
    est=np.sqrt(((W@K)*W).sum(-1)).transpose(1,0,2)
    err=float(abs(est-n).max());assert err<.002
    cap=np.load(B/'solver.npz')['caps']
    assert (n-cap[:,None]).max()<.002
    for z in range(51):
        ext=set(families[idx[z,12:]//12+50])
        for i in range(2):
            assert not set(families[np.flatnonzero(W[1,z,i])//28+50])&ext
    def choose(log):
        return np.where(idx%12>=8,log[...,11:].argmax(-1)+11,log[...,:11].argmax(-1))
    now=choose(x.transpose(0,2,1,3,4)).transpose(0,2,1,3)
    prev=choose(b)
    eligible=(prev[:,:4]==g[test,None]).all(1)
    harm=now!=prev[None,:,None,:];hits=np.zeros((2,51,2),bool)
    for r in range(2):
        for m in range(2):hits[m,:,r]=(now[m,:,r][:,[r,r+2]]==new[test,None]).all(-1)
        for j in (r,r+2):harm[:,:,r,j]=False
    external=harm[:,:,:,12:];own=harm[:,:,:,:12]
    passed=hits&~own.any(-1);globalPass=passed&~external.any(-1)
    def ci1(y):return ci(y.reshape(51,-1).mean(1),test)
    report=dict(eligible=count(eligible),score=ci1(hits[1]*1.-hits[0]),impact=ci1(external[1]*1.-external[0]),maxNormError=err)
    for m,tag in enumerate(['local','null']):
        report[tag]=dict(hits=count(hits[m]),local=count(passed[m]),localBoth=test[passed[m].all(-1)].tolist(),localHarm=count(own[m]),
            external=count(external[m]),by=[count(external[m]&((idx[:,12:]%12//4==i)[:,None]))for i in range(3)],meanNorm=float(n[:,m].mean()),
            eligibleHit=count(hits[m,eligible]),total=count(globalPass[m]),both=test[globalPass[m].all(-1)].tolist(),
            eligibleTotal=count(globalPass[m,eligible]),eligibleBoth=test[eligible&globalPass[m].all(-1)].tolist())
    print(report)
    # Independently count failures from the raw arrays, without the role masks.
    for m,tag in enumerate(['local','null']):
        results=[]
        for z,r in np.ndindex(51,2):
            flags=[]
            for j,k in enumerate(idx[z]):
                sl=slice(11,13) if k%12>=8 else slice(0,11)
                expected=new[test[z]]if j in [r,r+2]else a['base'][k,sl].argmax()
                flags.append(x[m,z,r,j,sl].argmax()==expected)
            results.append(all(flags))
        assert sum(results)==report[tag]['total']
    np.savez(C/'q10_results.npz',now=now,prev=prev,harm=harm,eligible=eligible,hits=hits)
    write(C/'contrast.json',report)
if __name__=='__main__':main()
