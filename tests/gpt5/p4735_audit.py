"""CPU reconstruction of frozen choices, activations, KRR, full logits, power denominators."""
from p4735_score import *
def run(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows'];labels=read(d/'arms.json')
    for path,h in read(R/'seal.json').items():assert sha(ROOT/path)==h
    assert read(d/'forecast.json')['sha']==sha(d/'forecast.npz')
    assert (d/'forecast.npz').stat().st_mtime<(d/'map.npz').stat().st_mtime
    s=np.load(d/'scores.npz');L=s['logits'].astype(float);u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    old=old34/tag;z=np.load(old/'map.npz');h=np.load(old/'forecast.npz')
    v=read(d/'audit.json')
    def check(k,x):v[k]=float(abs(x).max())
    j=np.array([i for i,r in enumerate(rows)if r['old']>=0 and r['frame']in [0,3]])
    ix=[rows[i]['old']+rows[i]['frame']//3 for i in j]
    t=np.load(old/'scores.npz')['logits'];a=read(old/'arms.json')
    lookup={'true':'true32'}
    prefix='clean2' if tag=='glm' else 'clean0'
    for k,l in zip(labels[-5:],['zero','lowm','lowp','highm','highp']):lookup[k]=prefix+l
    for k in ['natural','NR','ctrl','true','x0','x-1','x1','x-0.25','x0.25']:
        check(k,L[labels.index(k),j]-t[a.index(lookup.get(k,k)),ix])
    check('z',u['z'][0,j]-z['z'][0,ix]);check('gu',u['gu'][1,j]-z['gu'][3,ix])
    G=u['gu'].astype(float)
    check('pre',(u['emb']+u['H'].sum((0,2),dtype=float)+u['M'].sum(0,dtype=float))/u['rms'][0]-G[0])
    check('product',G[:,:,:3]/(1+np.exp(-G[:,:,:3]))*G[:,:,3:]-u['z'][:,:,:3])
    T=u['T'];check('mlp',T[-6:-2,1,4]-T[-6:-2,1,0])
    y=np.c_[z['z'][0,740:1048]-z['z'][3,740:1048],z['gu'][0,740:1048,3:]].astype(float)
    mean=y.reshape(154,2,-1).mean(0)
    c=np.array([(mean[r['frame']//2]+mean[r['frame']%2])/2 for r in rows])
    check('C',c-f['C'])
    for k in ['0','8','14']:
        x=np.concatenate([h['hs'+k][:,740:1048],f['hs'+k]],1).astype(float)
        x-=x[:,:308].mean(1,keepdims=True)
        x/=np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))
        aa,b,l=x@x[:,:308].transpose(0,2,1)
        K=(aa+b+l+aa*b)*.25
        weights=np.linalg.solve(K[:308]+np.eye(308)*.5,K[308:].T).T
        check('D'+k,weights@(y-np.tile(mean,(154,1)))-f['D'+k])
        if k=='14':check('plain',y.mean(0)+weights@(y-y.mean(0))-f['plain'])
    assert not set(x['name'].casefold() for x in rows[:1280])&set(x['name'].casefold()for x in read(old34/f'{tag}.json')['rows'])
    for point,ids in read(R/f'{tag}_balance.json').items():
        for q in range(4):
            sel=[i for i in ids if i%4==q]
            assert len(sel)==0 or np.sign(G[0,sel,3+int(point)]).sum()==0
    summary=read(R/f'{tag}_results.json')['sets']['all']
    for i,k in enumerate(labels):
        diff=L[i,:1280]-L[0,:1280]
        assert abs(((diff[:,:,None]-diff[:,None,:])**2).sum()/22/1280-summary['arms'][k]['E'])<1.e-6
    write(R/f'{tag}_audit.json',v);print(tag,'max',max(v.values()),'masks',len(labels))
    assert max(v.values())<.01,v
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
