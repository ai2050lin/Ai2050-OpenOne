"""Supplement: matched scientific/common-name geometry; avoid treating mere density as semantic superposition."""
from p4651_transfer import ci
from p4651_audit import *
def inspect(tag):
    d=np.load(L/tag/'plantgrad.npz')
    a=read(L/('qwen.json' if tag.startswith('q') else 'glm.json'))[:64]
    pairs=np.arange(64)^1
    token=lambda r:r['ids'][r['start']:r['end']]
    same=np.array([[bool(set(token(v['rows'][0]))&set(token(a[j]['rows'][2]))) for j in (i,i^1)] for i,v in enumerate(a)])
    out={'shared_token':same.sum(0).tolist()}
    W=d['wgram'].astype(float);Z=d['gram'].reshape(64,4,4,4,4).sum((2,4))
    # explicit inner products use physical projection weight coordinates
    w=np.load(L/tag/'plantsteps.npz');u=w['uj'];dy=w['dj'];m=u.shape[1]//2
    in0=u[:,:m].astype(float);dy=dy[:,:m].astype(float)
    gram0=in0@in0.transpose(0,2,1)
    blocks=np.split(dy,[u.shape[-1],(u.shape[-1]+dy.shape[-1])//2],axis=2)
    gg=np.stack([(gram0*(v@v.transpose(0,2,1))).sum((1,2)) for v in blocks],1)
    assert np.max(abs(gg.sum(1)**.5-w['norms'][2,:,1]))<1e-5
    out['W_energy']=[ci(g) for g in (gg/gg.sum(1,keepdims=True)).T]
    bg=np.zeros((64,m),bool)
    for i,v in enumerate(a):
        row=v['rows'][0];bg[i,row['start']:row['end']]=True
    out['W_nameOnlyNormRatio']=ci(np.sqrt((gram0*(dy@dy.transpose(0,2,1))*bg[:,None]*bg[:,:,None]).sum((1,2))/gg.sum(1)))
    for k in ['emb','norm','q','k','v','attention']:
        x=d[k].astype(float)
        x=x.reshape(64,4,-1)
        v=x[:,0];r=x[:,2]
        z=v-v.mean(0);sim=z@z.T
        eig=np.linalg.eigvalsh(sim)[::-1].clip(0)
        prop=eig/eig.sum()
        out[k]=dict(effective_rank=float(1/(prop**2).sum()),n90=int((prop.cumsum()<.9).sum()+1),sameGenus=ci(cosine(v,v[pairs])),centeredSameGenus=ci(cosine(z,z[pairs])),centeredTrueMinusWrong=ci(cosine(z,r-r.mean(0))-cosine(z,r[pairs]-r.mean(0))))
    zz=g=d['z'][:,0].astype(float).reshape(64,4,-1)
    c=[]
    for i in range(4):
        c.append([ci(cosine(zz[:,i],zz[:,j]))for j in range(4)])
    out['path_cosine']=c
    write(L/(tag+'_geometry.json'),out)
    for name in ['emb','norm','q','k','v','attention']:
        r=out[name];print(name,round(r['effective_rank'],2),r['centeredSameGenus'],r['centeredTrueMinusWrong'])
    print(out['W_energy'],out['W_nameOnlyNormRatio'])
if __name__=='__main__':inspect(sys.argv[1])
