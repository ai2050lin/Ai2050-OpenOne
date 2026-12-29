"""Audit the exploratory signed selector with an independent half-size kernel and exact directional slot order."""
from p4706_score import *
import json
def verify(tag):
    doc=read(R/f'{tag}.json')
    root=R/tag[0]
    select=np.load(R/f'{tag}_selector.npz')
    transfer=np.load(R/f'{tag}_transfer.npz')
    labels=np.array([1 if r['chosen']==(r['lo']<r['reflo'])else -1 for r in doc['train']+doc['rows']])
    test=labels[512:]
    ref=read(R/f'{tag}_selector.json')
    xmax=[]
    for k in (0,8,14):
        g=np.load(root/f'g{k}.npy').astype(float)[5:11].mean(0)
        g=g[::2]-g[1::2]
        g=g[:,::2]-g[:,1::2]
        g=g/max(1.e-5,np.trace(g)/256)
        coeff=np.linalg.solve(g[:,:256]+.025*np.eye(256),labels[:512:2])
        guess=np.ravel(np.column_stack([x*(coeff@g[:,256:]) for x in [1,-1]]))
        assert np.array_equal(np.sign(guess),select['new'+str(k)])
        xmax.append(float(np.abs(guess-transfer['pairedNone'+str(k)][:512]).max()))
        assert np.allclose(.5+.5*np.mean(np.sign(guess)*test),np.mean([ref[str(k)][q][0]for q in ['think','point']]))
    assert max(xmax)<.0001
    file=R/f'{tag}_cases.jsonl'
    with file.open(encoding='utf8')as f:
        for count,line in enumerate(f,1):
            row=json.loads(line)
            if count<=512:q=doc['rows'][count-1]
            elif count<=608:q=doc['cal'][count-513]
            else:q=doc['three'][((count-609)%1152//36)*108+int(row['track'][-1])*36+((count-609)%36)]
            assert row['input']==q['text']
    assert count==4064
    return dict(rows=count,half_kernel_error=max(xmax))
if __name__=='__main__':
    for key in ['selector_lock','late_diag']:old.verify(R/(key+'.json'))
    out={t:verify(t)for t in sys.argv[1:]or MODELS}
    print(out)
    if len(out)==3:
        if (R/'audit_extra.json').exists():assert out==read(R/'audit_extra.json')
        else:write(R/'audit_extra.json',out)
