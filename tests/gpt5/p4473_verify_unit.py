"""Read-only recount of final-position vs prefix and all-position U9998 ablations. Keep original receipts."""
import p4473_verify as v
import p4473_unit as u
from p4473_keys import BASE,check_write,file_sha,read,need,np,save,HERE,lines,floats
def verify():
    check_write(BASE,1024**2)
    need(file_sha(BASE/'verification.json')==u.REF,'initial')
    parent=read(BASE/'verification.json')
    rec=v.stage(u)
    _,q,s=u.design()
    pred,margin=v.scorecheck(u,q)
    y=np.array([x['gold'] for x in q['cases']])
    ig=np.arange(len(y))
    cols=floats(np.load(u.D/'units.npy'))
    raw=cols[:,0,:,0]
    orig=floats(np.load(v.l.D/'units.npy'))[:,0]
    need(np.array_equal(raw[:,-1],orig),'native')
    expected=np.stack([raw,raw*0,raw.copy(),raw*0],1)
    expected[:,2,-1]=0;expected[:,3,-1]=orig
    need(np.array_equal(expected,cols[:,:4,:,0]),'region check')
    need(np.array_equal(orig[ig^2],cols[:,6,-1,0]) and np.array_equal(orig[ig^1],cols[:,7,-1,0]),'pair check')
    for i,case in enumerate(lines(u.D)):
        need(case['z']==cols[i,:,-1,0].tolist(),'z')
    report=read(u.D/'conclusion.json')
    for j,arm in enumerate(u.ARMS):
        bad=pred[:,j]!=y;loss=margin[:,0]-margin[:,j]
        out=report['all'][arm]
        need(sum(bad)==out['damage'] and sum(pred[:,j]<0)==out['invalid'] and
             abs(loss.mean()-out['loss'])<1e-10 and abs(abs(loss).mean()-out['abs'])<1e-10,'effect')
    summary=dict(previous=u.REF,code=file_sha(HERE/'p4473_verify_unit.py'),unit=rec,local_only=True,
        decisions=int(pred.size),stages_checked=8,bytes=parent['bytes']+rec['bytes'])
    out=BASE/'verified_all.json'
    if not out.exists():save(out,summary)
    need(read(out)==summary,'readback')
    print(summary['bytes'],file_sha(out))
if __name__=='__main__':verify()
