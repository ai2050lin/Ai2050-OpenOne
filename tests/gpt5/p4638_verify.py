from p4638_base import *
from sklearn.feature_extraction.text import TfidfVectorizer
def main():
    check_write(L,1<<26)
    doc=read(L/'design.json');r=doc['rows'];lock=read(L/'lock.json')
    assert lock['time']<read(L/'stopped/plan.json')['start']<read(L/'test1/plan.json')['start']
    for f,h in lock['files'].items():assert sha(ROOT/f)==h
    for k in ['early1','fit1','pred2','test1','score1','grad1','update1','reload1']:valid(k)
    ix=lock['ts'];assert read(L/'test1/audit.json')['ix']==ix
    d=read(L/'score1/summary.json');y,z=np.load(L/'test1/y.npy').astype(float)
    base=np.load(L/'base.npz')['joint'][ix];e=np.load(L/'effect.npz');terms=np.load(L/'terms.npy')[ix]
    k0,k1=np.argmax(y,1),np.argmax(z,1);u=base.argmax(1);v=(base+e['second'][ix]).argmax(1)
    before=k0!=k1;correct=(u==k0)&(v==k1)
    assert d['leaders']['joint']['exact']==sum(correct&before)
    assert d['leaders']['joint']['fp']==sum((u!=v)&~before)
    # Mean of 55 squared pair differences from a centered L2 norm. Reweight by name, species and family.
    fam=np.array([r[i]['group'] for i in ix]);sp=np.array([r[i]['id']for i in ix])
    w=np.array([1/np.sum(sp==s)/len(set(sp[fam==f]))/len(set(fam))for s,f in zip(sp,fam)])
    assert abs(w.sum()-1)<1e-10
    def inner(a,b):
        a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
        return ((a*b).sum(1)@w)/5
    truth=z-y;prod=e['product'][ix];c=np.load(L/'score1/cells.npy')
    er=[inner(j-truth,j-truth)for j in c];assert np.allclose(er,d['cells'])
    test=np.load(L/'test1/grad.npy',mmap_mode='r')
    val=np.load(L/'test1/V.npy',mmap_mode='r')
    exact=[]
    for j,i in enumerate(ix):
        n=r[i]['n']
        exact.append(-.75*np.einsum('cpd,pd->c',test[j,:,3:3+n],val[j,:n][::-1],dtype='d'))
    err=np.max(abs(np.delete(c[7]-c[7,:,9,None],9,axis=1)-exact));assert err<.0002,err
    diag={}
    for k in ['raw2','raw3','independent','second','third','x14','name']:
        a=e[k][ix]-truth
        assert abs(inner(a,a)**.5-d['change'][k]['rms'])<1e-6
    for key,b in zip(['PD','PV','DV','PDV','calibrated'],[*terms.transpose(1,0,2),e['second'][ix]-e['independent'][ix]]):
        a=(e['independent'][ix] if key=='calibrated' else prod)
        resid=truth-a
        diag[key]=dict(energy=inner(b,b),twice=2*inner(resid,b),improvement=2*inner(resid,b)-inner(b,b))
    old=read(I/'design.json')['rows']
    cross={}
    for k in ['fit1','test1']:
        a,b=np.load(I/k/'y.npy').astype(float);oi=read(I/k/'audit.json')['ix'];p,q=np.load(L/k/'y.npy').astype(float)
        assert oi==read(L/k/'audit.json')['ix'][:len(oi)]
        m=a.argmax(1)!=b.argmax(1);n=p[:len(oi)].argmax(1)!=q[:len(oi)].argmax(1)
        cross[k]=dict(common=len(oi),sameFirst=int(sum(a.argmax(1)==p[:len(oi)].argmax(1))),flipA=int(m.sum()),flipB=int(n.sum()),both=int(sum(m&n)),sameSwitch=int(sum(m&n&(a.argmax(1)==p[:len(oi)].argmax(1))&(b.argmax(1)==q[:len(oi)].argmax(1)))))
    C=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in r])
    pp=np.array(doc['pairs']);n=np.array([o['n']for o in r]);a,b=pp.T
    def cos(u,v):return np.asarray(C[u].multiply(C[v]).sum(1)).ravel()
    ties=(abs(cos(a,a+1)+cos(b,b+1)-cos(a,b+1)-cos(b,a+1))<2e-10)&(abs(n[pp]-n[pp+1]).sum(1)==abs(n[pp]-n[pp[:,::-1]+1]).sum(1))
    g=read(L/'grad1/summary.json')
    tie=dict(pairs=int(sum(ties)),families=len({r[i]['group'] for i in a[ties]}),gain={k:float(np.mean(np.array(t['acrossGain']['per'])[ties]))for k,t in g['sets'].items()})
    guards=read(L/'guard.json');score=np.load(L/'reload1/scores.npy')
    lab=score[:,:,:,:11].argmax(-1);lab[:,:,24:28]=score[:,:,24:28,11:13].argmax(-1)
    gl=[i for i in range(30)if i>=20 or i%4>=2];teach=sorted(set(range(30))-set(gl))
    qual=(lab[:,0,:20]==np.array([r[i]['gold']for i,j,k in read(L/'update1/info.json')['panel']])[:,None]).all(1)
    for j,k in enumerate(read(L/'reload1/audit.json')['arms']):
        m=(lab[:,j,teach]==1).all(-1)&(lab[:,j,gl]==lab[:,0,gl]).all(-1)
        assert guards['arms'][k]['ok']['both']==sum((qual&m).reshape(-1,2).all(1))
        assert guards['arms'][k]['all']['both']==sum(m.reshape(-1,2).all(1))
    out=dict(gradientRebuild=float(err),correction=diag,cross=cross,ties=tie,strictPairs=int(qual.sum()//2),ok=True)
    write(L/'audit.json',out);print(out)
if __name__=='__main__':main()
