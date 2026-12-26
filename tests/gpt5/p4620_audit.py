from p4620_report import *
def main():
    check_write(B,1<<24)
    for tag in ['capture1','geometry1','edit2','path2']:
        path=checked(tag)
        plan=read(path/'plan.json')
        assert plan['seal']==sha(B/'seal.json')
        for k,h in plan['code20'].items():
            u=B.parent.parent/k
            if sha(u)!=h:u=next(f for f in B.glob('*/*.py') if sha(f)==h)
            assert sha(u)==h,(tag,k)
    for f,h in read(B/'lock.json')['files'].items():assert sha(ROOT/f)==h
    s=np.load(B/'edit2/scores.npy');assert s.shape==(11,51,24,13)
    panel=np.load(B/'panel.npz')
    K=np.load(B/'geometry1/k.npz')['K']
    sol=np.load(B/'solver.npz')
    coeff=sol['coeff']
    eff=np.concatenate([coeff,coeff[:1]*(sol['norm'][2]/sol['norm'][0])[None,:,:,None]],0)
    norms=np.sqrt(np.einsum('mzri,zij,mzrj->mzr',eff,K,eff))
    assert abs(norms[2]-norms[3]).max()<1.e-5
    assert (norms<=sol['caps']+.0001).all()
    rr=read(B/'rows.json')
    counts=read(B/'report.json')
    def select(q,j):
        return int(q[:11].argmax()) if j%12<8 else 11+int(q[11:].argmax())
    rows=0
    for j,k in enumerate(['teach','color','all','equal','joint']):
        two=one=0
        for z,i in enumerate(test):
            both=True
            for r in [0,1]:
                b=s[0,z];a=s[2*j+1+r,z]
                assert np.array_equal(a[[p^r for p in range(24)]],panel['edited'][j,z,r])
                hit=True
                for p in range(24):
                    wanted=new[i] if p%12 in (r,r+2)else select(b[p],p)
                    hit &= select(a[p],p)==wanted
                both &= hit;one+=int(hit);rows+=1
            two+=int(both)
        assert (one,two)==(counts[k]['full'],counts[k]['two'])
    for z,i in enumerate(test):
        for r in range(4):
            a=rr[z*12+r];n=a['end']
            for j in (0,4,8,852,856,860):
                b=rr[z*12+r+j]
                assert a['name']==b['name']and a['ids'][:n]==b['ids'][:n]
    more=np.load(B/'forecast.npz')
    assert np.array_equal(more['fold'],(families[test]%4).repeat(4))
    for fold in range(4):
        a=families[test][families[test]%4==fold];b=families[test][families[test]%4!=fold]
        assert not set(a)&set(b)
    assert np.max(abs(np.load(B/'path2/scores.npy')[[0,5,6]]-s[[0,5,6],:,12:]))<.002
    audit=dict(rows=rows,commonPrefixes=204,maxBudget=float((norms/sol['caps']).max()),matched=float(abs(norms[2]-norms[3]).max()),logits=read(B/'edit2/audit.json'),path=read(B/'path2/audit.json'))
    print(audit);write(B/'check.json',audit)
if __name__=='__main__':main()
