"""Check older intervention panel by direct regression and disjointness."""
import p4479_cross as x,p4473_verify as audit
from p4479_cross import np,need,BASE,file_sha,read,save,threadpool_limits,t0,lines,src,HERE,flow,p,old,check_write
@threadpool_limits.wrap(limits=3)
def run():
    check_write(BASE,2**20);s=audit.stage(x)
    need(file_sha(BASE/'verification.json')==x.REF and file_sha(old.D/'index.json')==x.TARGET,'source')
    _,q,config=x.design()
    r,t,z=x.score(q,config,False)
    need(t==lines(x.D) and r==read(x.D/'conclusion.json'),'report')
    src.write_csv(x.D/'pairs.csv',z)
    new=read(flow.D/'questions.json')['cases']
    sig=lambda v:{u['genus'] for u in v}
    diff=[u for u in q['cases'] if u['panel']=='diff']
    need(not sig(new)&sig(diff),'genus')
    def center(y):
        a=np.asarray(y[:,:,:11],float);return a-a.mean(axis=2,keepdims=True)
    v=np.load(x.D/'forecast.npz')
    yy=center(np.load(flow.D/'scores.npy'))
    repair=yy[:,flow.I['NZ']]-yy[:,flow.I['N']]
    srcz=audit.bits(np.load(flow.D/'block34.npz')['z']).astype(float)
    oldz=audit.bits(np.load(old.D/'block34.npz')['z']).astype(float)
    y=srcz[:,0]-srcz[:,flow.I['N']]
    dz=oldz[:,0]-oldz[:,old.I['H']]
    need(np.array_equal(dz,v['dz']),'dz')
    train=np.array([t0.fold(u['family']) for u in new]);test=np.array([t0.fold(u['family']) for u in q['cases']])
    rows=[]
    for i in range(5):
        a=train!=i;b=test==i
        need(not {u['family'] for u,z in zip(new,a) if z}&{u['family'] for u,z in zip(q['cases'],b) if z},'family')
        w=np.linalg.lstsq(y[a,None],repair[a],rcond=None)[0]
        rows.append(float(np.max(abs(dz[b,None]*w-v['vector'][b]))))
    need(max(rows)<1e-8,'forecast')
    summary=dict(stage=s,sources=x.REF,code=file_sha(HERE/'p4479_verify_cross.py'),novel_genera=len(sig(diff)),errors=rows)
    dest=BASE/'verification_cross.json'
    if not dest.exists():save(dest,summary)
    need(read(dest)==summary,'readback');print(file_sha(dest))
if __name__=='__main__':run()
