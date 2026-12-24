"""Replay independent ordering checks on CPU. Full staging kept separately from discarded pilot."""
from p4604_score import *
def control():
    doc,pnl=get64();sel,pairs,Z=groups64()
    d=prev();need(d.parent.name=='assoc2','invalid version')
    arr=np.load(d/'assoc.npz')
    a,v,h=[arr[k].astype(float)for k in ['key','value','neutral']]
    labels=np.array([0.,1.,0.,-1.])
    den=np.linalg.norm(v[:,1],axis=-1)
    errors=[]
    for i,pair in enumerate(doc['pairs']):
        actual=[u['text'].splitlines()[-1] for u in pnl['neutral'][8*i:8*i+8]]
        expect=[name for plant in pair['ab']for name in plant['names']]
        need(actual==expect*2,'name order')
        need([q['id']for q in doc['rows'][i*16:i*16+12:3]]==[p['id']for p in pair['ab'] for _ in [0,1]],'panel')
        target=.5*(h[i,0,0]-h[i,2,0])
        for j,u in enumerate((target,-target,v[i,3]),1):
            errors.append(float(np.max(np.linalg.norm((h[i,:4,j]-h[i,:4,0])-labels[:,None]*u,axis=-1))/den[i]))
    sham=float(np.max(abs((v[:,1]*v[:,3]).sum(-1)/den**2)))
    amp=float(np.max(abs(np.linalg.norm(v[:,3],axis=-1)/den-1)))
    weights=np.load(O/'weights.npz')
    for k,y in weights.items():
        if k=='cos':continue
        for i,p in enumerate(pairs):
            forbidden=np.array([p['family']==v['family']for v in doc['pairs'][:82]])
            need(not y[i*4:i*4+4].reshape(4,82,4)[:,forbidden].any(),'held-out family')
    need(max(errors+[sham,amp])<.0001,'control')
    return dict(denseLabelError=max(errors),shamCos=sham,shamNorm=amp)
def full(tag):
    report=control();sel,pairs,Z=groups64();n=len(sel)
    d=valid(tag);pr=jsonread(d.parent/'offline_plan.json')['design']
    need(pr['sources']==['assoc2','grad2','half1'],'version')
    a1,b1,c1=preflight('grad2','half1')
    s=np.load(d/'effects.npz')
    scores=s['scores'].astype(float)
    ref=np.load(G/'base.npy').reshape(-1,16,11)[sel]
    init=np.load(b1/'scores.npy').astype(float)
    truth=np.load(O/'relative.npz');states=truth['delta']
    r=jsonread(O/'report.json')
    geom=s['geometry']
    norms=np.load(R/'plan.npz')['norms'][8,sel]
    errN=[];errG=[];dev=[];mat=[];newStats={};strict=np.zeros((n,5,2,2),bool)
    for k,stage in enumerate((b1,c1)):
        u=np.load(stage/'updates.npz');w=u['r'];K=u['K']
        need(np.max(abs(w[...,0,1]))==0 and np.max(abs(w[...,1,4]))==0,'target rewrite leaked')
        if not k:
            norms2=np.einsum('ijcdp,ijcpq,ijcdq->ijcd',w,K,w)
            errN.append(float(abs(np.sqrt(norms2)/norms[:,None,None,:]-1).max()))
        else:
            norms2=np.einsum('icdp,icdpq,icdq->icd',w,K,w)
            errN.append(float(abs(np.sqrt(norms2)*2/norms[:,None,:]-1).max()))
        A=np.load(b1/'a.npy',mmap_mode='r');D0=np.load(stage/'d.npy',mmap_mode='r')
        for i in [0,23,24,31]:
            for j in [0,1]:
                a=A[i,j if not k else 1].reshape(-1,17408).astype(float)
                b=D0[i,j,0].reshape(-1,5120).astype(float)
                true=((a@a.T)*(b@b.T)).reshape(6,33,6,33).sum((1,3))
                errG.append(float(np.linalg.norm(true-K[i,j,0])/np.linalg.norm(true)))
    errN.extend([float(abs(np.sqrt(geom[...,k])*(1+k)/norms[:,None,:]-1).max())for k in range(2)])
    for i in range(n):
        orig=ref[i].argmax(-1)
        for j in range(5):
            for c,z in enumerate(Z[i]):
                def contrast(u):
                    other=np.delete(u,z,axis=-1)
                    return u[:,z]-np.log(np.exp(other).sum(-1))
                base=contrast(init[i,j if j<4 else 1])
                for b in range(2):
                    y=scores[i,j,c,b]
                    top=y.argmax(-1);a=6*b
                    ix=[a,a+1,a+3,a+4,12+2*b,13+2*b];prot=list(set(range(16))-set(ix))
                    strict[i,j,c,b]=(top[ix]==z).all()and(top[prot]==orig[prot]).all()
                    delta=contrast(y)-base
                    relix=[*range(a,a+6),*range(6-a,12-a),12+2*b,13+2*b,14-2*b,15-2*b]
                    dev.append(float(abs(delta[relix]-states[c,j,i,b]).max()))
    for g in [85,98]:
        on=np.array([p['group']==g for p in pairs])
        for j,k in enumerate(arm):
            for c in range(2):
                a=strict[on,j,c]
                need([int(a.sum()),int(a.all(1).sum())]==r[str(g)]['colors'][c]['arms'][k]['strict'],'joint')
    need(max(errN+errG)<.001 and max(dev)<1e-8,'tolerance')
    report.update(norm=max(errN),gram=max(errG),margin=max(dev),replicas=int(strict.size),scores=int(scores.size))
    save(O/'audit.json',report);print(report)
def finalize():
    for k in ['assoc2','grad2','half1','test1']:valid(k)
    files=list(Path(__file__).parent.glob('p4604_*.py'))+[p for p in O.rglob('*') if p.is_file()and p!=O/'final.json']
    digest={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(files)}
    save(O/'final.json',dict(phase=4604,parent=ref64,scope='single host, no central archive',valid=['assoc2','grad2','half1','test1'],excluded=['assoc1','grad1','superseded'],files=digest))
    for k,h in jsonread(O/'final.json')['files'].items():check(ROOT/k,h)
    print(len(digest),sha(O/'final.json'))
if __name__=='__main__':
    if sys.argv[-1]=='final':finalize()
    elif sys.argv[-1]=='control':print(control())
    else:full(sys.argv[-1])
