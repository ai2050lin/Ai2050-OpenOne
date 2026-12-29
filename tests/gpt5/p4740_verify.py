"""Independent reconstruction from pre-B14 features. Diagnostics do not refit the predictors."""
from p4740_score import *
from tools.power_analysis import check_phase
def verify(tag):
    d=R/tag;doc=read(R/(tag+'.json'));rows=doc['rows'];f=np.array([r['frame']for r in rows]);n=len(f);i=np.arange(n)
    for stem in ('cal_early','rows_early','calibration'):
        assert sha(d/(stem+'.npz'))==read(d/(stem+'.json'))['sha']
    order=['cal_early.json','cal_map.npz','calibration.json','reference.json','rows_early.json','rows_map.npz','scores.npz']
    ts=[(d/k).stat().st_mtime_ns for k in order]
    assert ts==sorted(set(ts))
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    e=np.load(d/'rows_early.npz');m=np.load(d/'rows_map.npz');c=np.load(d/'cal_early.npz')
    train=np.load(old38/tag/'early.npz');Y=np.load(old39/tag/'train.npz')['Y'];mu=Y.mean(0)
    eq={}
    for k in ['0','8','14']:
        x=train['hs'+k].astype(float);val=0.
        def sim(q):
            def norm(b):
                y=b-x.mean(1,keepdims=True)
                return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-12)
            a,b,h=np.einsum('knd,kmd->knm',norm(q),norm(x),optimize=True)
            return ((a+1)*(b+1)-1+h)*.25
        beta=np.linalg.solve(sim(x)+np.eye(len(Y))*.5,Y-mu)
        for data in (c,e):
            for q,v in zip(np.array_split(data['hs'+k].astype(float),8,axis=1),np.array_split(data['p'+k],8)):
                val=max(val,float(np.abs(mu+sim(q)@beta-v).max()))
        eq['krr'+k]=val
    assert np.array_equal(m['pos'],[len(r['ids'])-1 for r in rows])
    full=np.load(d/'scores.npz');keys=read(d/'rows_arms.json')
    raw=full['logits'].astype(float)
    assert raw.shape==(len(keys),3072,11) and np.isfinite(raw).all() and np.isfinite(full['kl']).all()
    l=dict(zip(keys,center(raw)));D=l['D'];J=l['J'];h=float(m['half'])
    s=(l['plus']-l['minus'])/(2*h)
    t=np.load(d/'rows_track.npz')['levels'].astype(float)
    eq.update(lens=float(abs(center(t[-1])-np.stack([D,l['plus'],l['minus']])).max()),
              exact=float(abs(J-l['true']).max()),opposite=float(abs(D[i^1]-l['other']).max()),
              product=float(abs(m['gu'].astype(float).prod(-1)-m['z']).max()))
    assert max(eq.values())<.01 and max(eq['krr'+k] for k in ['0','8','14'])<1.e-8,eq
    z=m['z'].astype(float);dz=z[2]-z[1]
    v=mu[3:14]/np.linalg.norm(mu[3:14]);a=(s@v)[:,None]
    def frac(x,y):return 1-err(x,y).sum()/sq(x).sum()
    def by(x):return np.stack([x[f==j].mean(0)for j in range(16)])[f]
    def re(x):return x-by(x)
    angle=dict(coverage=frac(s,a*v),individual=frac(re(s),re(a)*v),flip=int((a<0).sum()),
               change=frac(s-s[i^1],(a-a[i^1])*v),gain=split(a,f))
    diag={};gold=np.array([r['gold']for r in rows])
    for k in ['p0','p8','p14','14n16','14global','14wrong','mean16']:
        P=e[k];b=(P[:,3:14]@v)[:,None]
        diag[k]=dict(gain=frac(a,b),gainWithin=frac(re(a),re(b)),format=frac(a-a[i^1],b-b[i^1]),
            DS=frac(J-D,P[:,3:14]*np.clip(P[:,2:3],-e['cap'],e['cap'])),direct=frac(J-D,P[:,25:36]))
    # Mechanism check on actual receiver with a matched transfer of the format offset
    Sh=(l['sharedP']-l['sharedM'])/(2*h)
    fac={}
    for label,X in dict(S=s,D=D,gain=a,dz=dz[:,None]).items():
        means=np.stack([X[f==j].mean(0)for j in range(16)])
        coefs=[]
        for mask in range(1,16):
            sign=np.array([(-1)**((j&mask).bit_count()) for j in range(16)])
            coefs.append(float(sq((sign[:,None]*means).mean(0))))
        fac[label]=(np.array(coefs)/sum(coefs)).tolist()
    benefit={}
    for k in ['D','J','nat','NR','zero','few','global','true']:
        w=top(l[k]);start=top(D);end=top(J)
        count=lambda t:int(t.sum())
        benefit[k]=dict(gold=count(w==gold),gain=count((w==gold)&(start!=gold)),loss=count((w!=gold)&(start==gold)),
            restored=count((start!=end)&(w==end)),damage=count((start==end)&(w!=end)),ties=count(margin(l[k],rank(l[k]))==0),
            outside=count((w!=start)&(w!=rank(D)[:,1])),full=count(full['tokens'][keys.index(k),:,0]==np.array(doc['cols'])[gold,0]))
    # Compare per-object binary flip flags for a future study, not a new gate.
    observed=(top(D)!=top(J)).reshape(384,8).any(1)
    pd=observed.mean()
    power=check_phase(max(.00001,pd/2),384,max(pd,1/384))
    diff=s-s[i^1];pre=s-Sh
    moved=dict(common=frac(by(diff),by(pre)),individual=frac(re(diff),re(pre)),gain=frac(diff@v[:,None],pre@v[:,None]),
               orthogonal=frac(diff-(diff@v[:,None])*v,pre-(pre@v[:,None])*v))
    verdict=dict(check=eq,angle=angle,pred=diag,walsh=fac,real=benefit,format=moved,power=power,names=int(observed.sum()),times=ts)
    write(R/(tag+'_verify.json'),verdict)
    print(tag,eq,benefit['few'],moved)
if __name__=='__main__':
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h,k
    assert sha(src/'p4740_retry.py')==(R/'retry.sha256').read_text().strip().lower()
    for k in sys.argv[1:]or list(MODELS):verify(k)
