"""Replay versioned local checks, keeping earlier manifests intact."""
import p4479_verify as a,p4479_verify_cross as b,p4479_native as native
from p4479_native import BASE,old,need,np,check_write,read,save,file_sha,HERE,src,lines,threadpool_limits
@threadpool_limits.wrap(limits=3)
def run():
    a.main();b.run()
    check_write(BASE,2**20)
    manifest=read(BASE/'verification.json')
    stats=manifest['stages']
    stats['cross']=read(BASE/'verification_cross.json')['stage']
    stats['native']=a.audit.stage(native)
    _,q,s=native.design()
    result,tab,summary=native.score(q,s,False)
    need(result==read(native.D/'conclusion.json') and tab==lines(native.D),'native report')
    src.write_csv(native.D/'pairs.csv',summary)
    last=''
    for k in ['trace','paths','predict','causal','joint','cross','native']:
        v=stats[k];need(v['start']>last,'chronology');last=v['end']
        reasons=read(BASE/k/'preflight.json')['matches']
        need(all(z['reasons']==['shared_domain'] for z in reasons),'dedup')
    nativeout=np.load(native.D/'scores.npy')
    expected=np.load(old.D/'scores.npy')[:,[old.I['H'],old.I['HZ']],:15]
    need(np.array_equal(nativeout[:,:2,:15],expected),'replay')
    trial=nativeout[:,:,:11].astype(float)
    change=trial[:,1]-trial[:,0]
    order=np.array([v['panel']=='diff' for v in q['cases']])
    def energy(x):return ((x[order]-x[order].mean(1,keepdims=True))**2).sum()
    for j,k in enumerate(native.NAMES):
        R=1-energy(trial[:,j]-trial[:,1])/energy(change)
        need(abs(R-result['diff'][k]['R'])<1e-10,'native energy')
    report=dict(stages=stats,reference=native.REF,bytes=sum(v['bytes'] for v in stats.values()),
        code=file_sha(HERE/'p4479_verify_all.py'),matched=expected.size,prior=native.x.REF,local_only=True)
    fn=BASE/'verification_all.json'
    if not fn.exists():save(fn,report)
    need(read(fn)==report,'readback')
    print(file_sha(fn))
if __name__=='__main__':run()
