"""Independent scalar replay of held interactions, eligibility, side effects and norm tests."""
from p4623_base import *
def main():
    check_write(V,1<<22)
    tags=['screen1','learn1','predict1','core1','guard1']
    for tag in tags:
        d=checked23(tag)
        for f,h0 in read(d/'plan.json')['code23'].items():assert sha(V.parent.parent/f)==h0,(tag,f)
    p=V/'predict1'
    end=(p/'progress.log').read_text().splitlines()[-1][:19]
    for tag in tags[3:]:
        d=V/tag
        assert end<read(d/'plan.json')['start']
        assert read(d/'audit.json')['forecast']==sha(p/'forecast.npz')
    rows=read(V/'pairs.json')
    assert len(rows)==len(set(x['family']for x in rows))
    assert not set(r['family']for r in rows)&set(r['family']for r in read(old)['pairs'])
    initial=np.load(V/'screen1/scores.npy')
    assert all((initial[r['ids'],:11].argmax(-1)==r['gold']).all()for r in rows)
    a=np.load(V/'core1/out.npz');b=np.load(V/'guard1/out.npz')
    score=a['edits'].astype(float);base=a['base'].astype(float)
    seq=b['edits'].astype(float);b0=b['base'].astype(float)
    p=np.load(V/'predict1/forecast.npz')
    K=p['K'];W=p['W']
    norms=a['norms'];Bnorm=np.load(V/'learn1/assoc.npz')['stats'][:,0]
    totals=read(V/'behavior.json')
    act=np.load(V/'actual.npz')
    mx=np.zeros(4);records=0
    def axis(t,r):
        return (t[2,r['target']]-t[2,r['gold']])-(t[3,r['target']]-t[3,r['gold']])
    for m,method in enumerate(['plain','guard']):
        for l,phase in enumerate(['none','true','swap','refresh']):
            w=[0,1,2,1][l]
            free=local=learn=damage=qualified=0
            ids=[]
            for z,u in enumerate(rows):
                successes=[]
                answers=[]
                eligible=all(base[z,0,i,:11].argmax()==u['gold']for i in range(12,20))
                for i in range(2):
                    vec=W[z,m,l,i]
                    assert set(np.flatnonzero(vec))<=({8,9}if l==3 else {0,1})
                    norm,combo,dot=norms[z,m,l,i]
                    mx[0]=max(mx[0],abs(norm-.8),abs(norm-np.sqrt(vec@K[z]@vec)))
                    sign=[0,1,-1,1][l]
                    mx[1]=max(mx[1],abs(combo**2-(norm**2+(sign*Bnorm[z])**2+2*sign*dot)))
                    if m:assert abs(K[z,(8 if l==3 else 0)+(i^1)]@vec)<1e-5
                    target=[];protect=[]
                    for a0 in range(20):
                        if a0<8:
                            before=base[z,0,a0+12];after=score[z,m,l,i,a0]
                        else:
                            before=b0[z,0,a0-8];after=seq[z,m,l,i,a0-8]
                        sl=slice(11,13)if 12<=a0<16 else slice(11)
                        if a0<8 and a0%2==i:
                            target.append(after[sl].argmax()==u['target'])
                        else:protect.append(before[sl].argmax()==after[sl].argmax())
                        records+=1
                    learn+=all(target);local+=all(target) and all(protect[:-4])
                    ok=all(target) and all(protect);free+=ok;successes.append(ok)
                    qualified+=ok and eligible
                    damage+=protect.count(False)
                    for q in range(2):
                        calc=0.
                        for state,arm,mult in [(w,l,1),(0,0,-1)]:
                            j=8*state+4*q
                            calc+=mult*sum((K[z,j+2,k]-K[z,j+3,k])*v0 for k,v0 in enumerate(W[z,m,arm,i])if v0)
                        mx[2]=max(mx[2],abs(calc-p['pred'][q,z,m,l,i]))
                    temp=[]
                    for j,k in enumerate(['q13','q14','micro']):
                        qr=16 if j==1 else 12
                        h=axis(score[z,m,l,i,j*4:j*4+4],u)-axis(base[z,w,qr:qr+4],u)
                        h-=axis(score[z,m,0,i,j*4:j*4+4],u)-axis(base[z,0,qr:qr+4],u)
                        S,R=act[k][z,m,l]
                        mx[3]=max(mx[3],abs(h-(R+(-1)**i*S)))
                if all(successes):ids.append(z)
            t0=totals[method+'_'+phase]
            assert [learn,local,free,qualified,damage,ids]==[t0[k]for k in ('goals','local','full','eligibleFull','harm','ids')]
    print('records',records,mx)
    assert max(mx)<.002
    write(V/'audit.json',dict(rows=records,maxError=mx.tolist(),forecastEnd=end,stages=tags))
if __name__=='__main__':main()
