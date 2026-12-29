from p4705_score import *
def main(tg):
    f=R/tg[0]
    old.verify(R/'conditional_lock.json')
    if tg!='qwen':assert (R/'conditional_lock.json').stat().st_mtime_ns<(f/'plan.json').stat().st_mtime_ns
    doc=read(R/f'{tg}.json')
    cal=center(np.load(prev02/tg[0]/'arms.npz')['cal']).reshape(64,3,11)
    pick=np.array([r['chosen'] for r in doc['rows']])
    sign=(2*pick.astype(int)-1)[:,None]
    single=np.repeat(cal[:,2]-cal[:,0],16,axis=0)*sign
    train=response(np.load(f/'train.npz'))
    test=response(np.load(f/'test.npz'))
    early=np.load(f/'pred.npz')
    y=test[:,:11];d=test[:,24:]
    def coef(x):return dot(train[:,:11],x).sum()/sq(x).sum()
    a=coef(train[:,24:]);b=coef(single[:n])
    ai=dot(y,d)/sq(d)
    best=ai[:,None]*d
    signed=(y*sign[n:]).reshape(32,8,2,11).mean(2)
    others=np.repeat((signed.sum(1,keepdims=True)-signed)/7,2,axis=1).reshape(n,11)*sign[n:]
    estimates=dict(h8=a*early['h8'][:,24:],h14=a*early['h14'][:,24:],known=a*d,
                   single=b*single[n:],optimal=best,other=others)
    den=total(sq(y-train[:,:11].mean(0)))
    assert np.allclose(sq(y-a*d),sq(y-best)+sq(best-a*d))
    scores={k:ci(1-total(sq(y-v))/den)for k,v in estimates.items()}
    res=dict(estimate=scores,a=a,b=b,angle=ratio(sq(y-best),sq(y)),drift=ratio(sq(best-a*d),sq(y)))
    write(R/f'{tg}_cond.json',res)
    print(tg,'conditional',round(a,4),[(k,round(v[0],4))for k,v in scores.items()],'orthogonal',res['angle'],'drift',res['drift'])
if __name__=='__main__':
    for tg in sys.argv[1:]or MODELS:main(tg)
