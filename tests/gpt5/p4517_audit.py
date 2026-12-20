"""P4517 local checks using accessible artifacts, separate from inferential decisions."""
from p4517_added import *
from scipy.special import logsumexp
def audit17():
    q=prior17();path=BASE17/'audit.json'
    log=cpu_log(BASE17)if not path.exists() else lambda *r:None
    log('start',0,6)
    roots=[A17,G17,X17,L17,U17,TR17,E17,ADD17]
    stages={r.name:check17(r) for r in roots}
    for r in roots:
        cfg=read(r/'offline_plan.json')
        need(cfg['snapshot']==q['snapshot'] and all(stages[k]==h for k,h in cfg['inputs'].items()),r.name)
    m=layout16();z=join16(m);p=read(D17/'questions.json')
    need(p==prompts17(m) and file_sha(D17/'questions.json')==read(G17/'offline_plan.json')['inputs_digest'],'prompts')
    ids=np.array([v['j']for v in p]);raw=np.load(D17/'token.npy').astype(float)
    beg=np.cumsum([0,*map(len,q['design']['choices'])]);scores=np.stack([logsumexp(raw[:,lo:hi],axis=1)for lo,hi in zip(beg,beg[1:])],1)
    need(abs(scores-z[ids,:11]).max()<1.e-5,'real final')
    log('source',1,6)
    rec=readcsv16(L17);units=readcsv16(U17);tr0=readcsv16(TR17)
    ix0=np.array([int(v['old'])for v in rec]);ix1=np.array([int(v['new'])for v in rec])
    diff=scores[ix1]-scores[ix0];c=np.load(L17/'local'/'components.npz')
    heads=np.load(L17/'local'/'heads.npy',mmap_mode='r')
    closure=heads.sum((0,2),dtype=float)+c['directMLP'].sum(0)+c['headError'].sum(0)+c['unitError'].sum(0)+c['tokenError']+c['scale']
    error=float(abs(closure-diff).max());need(error<1e-4 and abs(c['score']-diff).max()<1e-9,'full sum')
    for j,v in enumerate(rec):
        gap=diff[j,inv.HUES.index(v['reference'])]-diff[j,inv.HUES.index(v['competitor'])]
        need(abs(sum(float(v[k])for k in ['attention','mlp','scale','numerical'])-gap)<1e-5,'account')
    log('components',2,6)
    # Independent quadrature and direct down-column multiplication using the original BF16 product.
    with np.load(D17/'b34.npz')as ar:
        rawZ=B17(ar['z'][:,[9998,7339]]).astype(float)
        down=ar['down'][:,[9998,7339]].astype(float)
    wt=raw17(m,ids,40).astype(float);sc=1/np.sqrt((wt*wt).mean(1)+1.e-6)
    mult=(rawZ[ix1]-rawZ[ix0])*(sc[ix1]+sc[ix0])[:,None]/2
    points,weights=np.polynomial.legendre.leggauss(16)
    C=[]
    for lo,hi in zip(beg,beg[1:]):
        change=raw[ix1,lo:hi]-raw[ix0,lo:hi]
        path0=raw[ix0,lo:hi][:,None]+(points+1)[None,:,None]/2*change[:,None]
        prob=np.exp(path0-logsumexp(path0,axis=2,keepdims=True))
        C.append(((prob@down[lo:hi])*weights[None,:,None]).sum(1)*mult/2)
    term=np.stack(C,1)
    for k,unit in enumerate([9998,7339]):
        vs=[r for r in tr0 if int(r['unit'])==unit]
        need(len(vs)==len(rec),'trace rows')
        for j,v in enumerate(vs):
            a,b0=inv.HUES.index(v['gold']),inv.HUES.index(v['alternative'])
            need(abs(term[j,a,k]-term[j,b0,k]-float(v['term']))<1e-5,'unit')
            need(abs(sum(float(v[t]) for t in v if t.startswith(('att','mlp')) or t in ['upScale','upRound'])-float(v['dUp']))<1.e-8,'up')
            need(abs(sum(float(v[t])for t in ['gateComponent','upComponent','bfProduct'])-float(v['term']))<1.e-7,'prod')
            if not k:need(abs(float(v['term'])-float(units[j]['u9998']))<3.e-6,'cross')
    log('units',3,6)
    rows=readcsv16(A17);n=len(rows);counts=Counter()
    for r in rows:
        common=r['bare'].split();full=r['full'].split();ref=r['gold']
        if len(set(common))==1 and '?' not in common:
            if all(x==ref for x in full):counts['retain' if ref in common else 'rescue']+=1
            if '?'not in full and ref not in full:counts['reverse' if ref in common else 'fail']+=1
    need(dict(counts)==dict(rescue=7,reverse=7,retain=150,fail=129),'cohort')
    # Rebuild regressors with the same grouping but fit explicit folds, independently of bootstrap matrices.
    x=np.load(L16/'local'/'scores.npy',mmap_mode='r');lin=np.load(TR17/'local'/'projection.npz')
    invmap={j:i for i,j in enumerate(ids)};full,base,_=channels16(m)
    u=full[:,0][:,[1,4]];v=base[:,0];a=np.vectorize(invmap.get)(u);b0=np.vectorize(invmap.get)(v)
    g=bygen17(m);fam=np.array([r['family']for r in rows]);weight=np.zeros(n)
    for _,ii in g:weight[ii]=1/len(ii)
    def test17(features,t):
        def pack(val):return (val*np.sqrt(weight[:,None,None])).reshape(n,-1)
        y=pack(t);d=np.stack(list(map(pack,features)),2);pred=np.zeros_like(y)
        for family in set(fam):
            other=fam!=family;l=d[other].reshape(-1,len(features));gram=l.T@l
            if len(features)>1:gram=gram+np.diag(np.diag(gram)*1.e-6+1.e-14)
            coef=np.linalg.solve(gram,l.T@y[other].ravel())
            if len(features)==1:coef=np.maximum(coef,0)
            pred[~other]=d[~other]@coef
        return float(1-np.square(y-pred).sum()/np.square(y).sum())
    targets=zero16(scores[a]-scores[b0])
    direct={}
    for key,col in [('u9998',0),('selectedUnit',1)]:
        need(all(x0[0]==7339 for x0 in book(U17)['heldFamily'].values()),'same unit')
        for h,tag in enumerate(['NP_PN','PN_NP']):
            r=test17([zero16(term[h:2*n:2,:,col])[:,None]],targets[:,1-h:2-h])
            obs=next(v0 for v0 in readcsv16(U17,'pairs.csv')if v0['method']==key and v0['direction']==tag)
            need(abs(float(obs['cal'])-r)<2.e-6,'fit '+key);direct[key+'_'+tag]=r
    log('raw fits',4,6)
    rawProj=lin['raw'];norm=lin['norms'];d=lin['gamma'];extra={}
    for lo,hi,tag in [(20,28,'hs20_27'),(28,33,'hs28_32'),(34,35,'hs34')]:
        zz=[]
        for layer in range(lo,hi):
            r0=rawProj[layer*2]*norm[layer*2,:,None,None]
            zz.append((r0[:,0]*r0[:,1]*expit(r0[:,0]))[:,:2]@d[:2])
        proj=np.mean(zz,0)
        stat=x[lo:hi,:,3].mean(0,dtype=float)
        X=zero16(stat[u]-stat[v])[:,::-1];Y=zero16(proj[a]-proj[b0])[:,::-1]
        for key,feats in [('pair',[X,Y]),('lens',[X]),('two',[Y])]:
            out=next(t for t in readcsv16(E17,'pairs.csv') if t['scope']=='taxon'and t['window']==tag and t['method']==key)if key=='two' else next(t for t in readcsv16(ADD17)if t['scope']=='taxon'and t['window']==tag and t['method']==key)
            val=test17(feats,targets);need(abs(val-float(out['R']))<2.e-6,'refit '+tag+key);extra[tag+'_'+key]=val
    log('joint fits',5,6)
    result=dict(phase=4517,scope=MODE15,receipt=None,parent=P16HASH,stages=stages,code={p.name:file_sha(p)for p in sorted(HERE.glob('p4517_*.py'))},
        checks=dict(cases=len(p),pairs=len(rec),closure=error,trace=len(tr0),cohort=dict(counts),direct=direct,early=extra),
        limits='One node and one model. Known subjects, selected cases, no hidden edits, no claim of unique address, causality or capacity. Refit slopes conditional on exposed features. No 20 genera of matched corrections. Negative gates remain negative.')
    if not path.exists():save(path,result)
    need(read(path)==result,'audit drift');log('done',6,6)
    print(parent.now(),file_sha(path),result['checks'])
if __name__=='__main__':
    with threadpool_limits(limits=3):audit17()
