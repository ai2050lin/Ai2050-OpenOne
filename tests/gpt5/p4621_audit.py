from p4621_solve import *
def main():
    check_write(C,1<<23)
    for tag in ('kernel1','trace1','edit1','causal1'):
        d=ready(tag);p=read(d/'plan.json')
        assert p['seal']==sha(C/'seal.json')
        for f,h in p['code21'].items():
            if sha(C.parent.parent/f)!=h:assert any(sha(u)==h for u in C.glob('*/*.py')),f
    for p,h in read(C/'lock.json')['files'].items():assert sha(ROOT/p)==h,p
    W=np.load(C/'edits.npz');M=W['weights'];q=W['queries'];panel=read(C/'panel.json')
    K=np.load(C/'kernel1/bank.npz')['K']
    out=np.load(C/'edit1/scores.npz')
    norms=np.sqrt(((M@K)*M).sum(-1))
    normerr=float(abs(norms.transpose(1,2,0)-out['norm']).max())
    origCap=np.load(B/'solver.npz')['caps']
    assert normerr<.002 and norms[1].max()<2.0001 and (norms[2]-origCap).max()<.002
    y=out['y'];b=out['b']
    report=read(C/'local.json');ext=read(C/'external.json')
    for mode in (0,1,2):
        success=two=errors=0
        for z,i in enumerate(test):
            both=True
            f=set(families[panel[z]['hold']])
            assert len(f)==4 and families[i]not in f
            for r in (0,1):
                nz=np.flatnonzero(M[mode,z,r])
                assert not f&set(families[nz//28+50])
                if mode==1:assert all(v//28==z and v%4<2 for v in nz)
                if mode:
                    ok=True
                    for j in range(24):
                        base=b[(j//12)*612+12*z+j%12]
                        a=y[z,r,24*mode+j]
                        sl=slice(11)if j%12<8 else slice(11,13)
                        target=new[i]if j%12 in [r,r+2]else base[sl].argmax()
                        ok &= a[sl].argmax()==target
                    both&=ok;success+=int(ok)
                if mode!=1:
                    for j,row in enumerate(q[z]):
                        assert row//12+50 in panel[z]['hold']
                        sl=slice(11) if row%12<8 else slice(11,13)
                        errors+=int(b[612+row,sl].argmax()!=y[z,r,(0 if not mode else 72)+j,sl].argmax())
            two+=int(both)
        k=['dual','latin','expanded'][mode]
        if mode:assert success==report[k]['full']and two==report[k]['two']
        if mode!=1:assert errors==ext[k]['total']
    print('verified',normerr,norms.mean((1,2)))
    write(C/'audit.json',dict(normError=normerr,meanNorm=norms.mean((1,2)).tolist(),externalRows=4896,localNew=204))
if __name__=='__main__':main()
