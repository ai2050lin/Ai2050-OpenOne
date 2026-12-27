from p4678_metrics import *


def report_stress(tag):
    old.verify(B/'stress_lock.json')
    d=B/(tag[0]+'s')
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert sha(d/'pred.npz')==read(d/'forecast.json')['digest']
    rows=read(B/f'{tag}_stress.json')
    def flatten(x):
        return x[:640].reshape(160,4,-1).astype(float)
    raw=np.load(d/'scores.npy')
    anon=raw[640:].reshape(-1,4,11)[[r['end']-r['start']-1 for r in rows[:640:4]]]
    z=flatten(raw)
    v=flatten(np.load(d/'pred.npz')['joint14'])
    b=v[:,:,0]
    arms={k:flatten(x) for k,x in np.load(d/'arms.npz').items()}
    gold4=gold[:,S]
    ok=z.argmax(2)==gold4
    eligible=valid&ok.all(1)&~(anon.argmax(2)==gold4).all(1)
    first=b*np.array([1,-1,1,-1])>0
    D=np.load(U/(tag[0]+'t')/'operations.npz')['direct']
    p=flatten(np.load(d/'last.npy',mmap_mode='r')[28]@D)[:,:,0]/(D@D)
    real=p[:,[1,0,3,2]]-p
    out=dict(count=int(eligible.sum()),groups=int(eligible.reshape(40,4).any(1).sum()),
          n=int(first.sum()),per=first.sum(0).tolist(),near=stat(first[:,:2]),far=stat(first[:,2:]),
          D=stat(signal(z),valid),projection=stat(real[:,::2]),absdose=stat(abs(b)),
          pos=int(((real*np.array([1,-1,1,-1]))>0).sum()),
          dose_R=r2(b,real),sample_margin=margin(z)[1].tolist(),sample_pred=b[1].tolist(),
          centered_R=r2(indiv(col(v[:,:,1:12])),indiv(col(arms['positive']-z))),
          actions={})
    for name,x in dict(natural=z,**arms).items():
        good=x.argmax(2)==gold4
        flip=x.argmax(2)==gold4[:,[1,0,3,2]]
        out['actions'][name]=dict(hits=int(flip[valid].sum()),damage=int((ok&~good)[~valid].sum()),
            base=int(ok[~valid].sum()),qualified_flip=int(flip[eligible].sum()),
            reverse_hits=int(flip[valid].all(1).sum()),example=[colors[g] for g in x[1].argmax(1)])
    write(B/(tag+'_stress_metrics.json'),out)
    print(tag,out)


if __name__=='__main__':
    for tag in sys.argv[1:] or models:
        report_stress(tag)
