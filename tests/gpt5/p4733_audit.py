"""CPU readback: all three cells, reconstruction, forecasts, contrasts and safeguards."""
from p4733_score import *
def audit(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows']
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert sha(src/'p4733_retry.py')==read(R/'retry.json')['sha']
    assert sha(src/'p4733_stream.py')==read(R/'retry3.json')['sha']
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    assert sha(d/'forecast.npz')==read(d/'forecast.json')['sha']
    assert (d/'forecast.npz').stat().st_mtime<(d/'routes.npz').stat().st_mtime
    q=read(d/'audit.json')
    U=np.load(d/'routes.npz');F=np.load(d/'forecast.npz');E=np.load(prev/tag/'train.npz');Z=np.load(prev/tag/'discover.npz')
    ze=Z['trainZ'][:,Z['ix']].astype(float);zs=ze.mean(0)
    for b in (0,8,14):
        x=np.concatenate([E[f'hs{b}'],F[f'hs{b}']],1).astype(float)
        x-=x[:,:256].mean(1,keepdims=True)
        x/=np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))
        a,r,l=x@x[:,:256].transpose(0,2,1)
        K=(a+r+l+a*r)/4
        expected=zs+K[256:]@np.linalg.solve(K[:256]+.5*np.eye(256),ze-zs)
        q['forecast'+str(b)]=float(abs(expected-F['h'+str(b)]).max())
    gu=U['gu'].astype(float);prod=(gu[:,:,:3]/(1+np.exp(-gu[:,:,:3])))*gu[:,:,3:]
    q['productCPU']=float(abs(prod-U['prod'][:,:,:3]).max())
    exact=(U['H'].sum((0,2),dtype=float)+U['M'].sum(0,dtype=float)+U['emb'])[256:]/U['rms'][0]
    q['preCPU']=float(abs(gu[0]-exact).max())
    sel=U['chosen']
    assert (sel[:,0]!=sel[:,1]).all()
    assert np.array_equal(sel[:,0],U['stats'][:,0].argmax(-1))
    assert np.array_equal(U['ix'],Z['ix'][:32])
    S=np.load(d/'scores.npz');L=S['logits'].astype(float)
    arms=read(d/'arms.json')
    assert np.array_equal(S['tokens'][0,:,0],S['tokens'][arms.index('restore'),:,0])
    assert all(rows[i]['group']==rows[i^2]['group']and rows[i]['side']==rows[i^2]['side'] for i in range(1060))
    assert len({r['kind']for r in rows[:800]})==200
    assert all(rows[i]['gold']==rows[i^1]['gold']==rows[i^2]['gold'] for i in range(800))
    assert all(r['R'][-1]<len(r['ids'])-1 for r in rows)
    oldL=np.load(prev/tag/'scores.npz')['logits']
    q['anchor_history']=float(abs(oldL[0,376:380]-L[0,-4:]).max())
    q['first_history']=float(abs(oldL[1,376:380]-L[1,-4:]).max())
    q['all_history']=float(abs(oldL[3,376:380]-L[arms.index('all32'),-4:]).max())
    rec=read(R/f'{tag}_results.json')
    for i,a in enumerate(arms):
        diff=(L[i,:800]-L[0,:800])
        assert abs(((diff[:,:,None]-diff[:,None,:])**2).sum((1,2)).mean()/22-rec['masks']['plant']['arms'][a]['E'])<1e-5
    write(R/f'{tag}_audit.json',q)
    print(tag,q,flush=True)
    assert max(q.values())<.01
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
