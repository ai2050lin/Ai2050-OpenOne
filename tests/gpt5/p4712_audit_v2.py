"""Verify recorded data identity, prospective operators, marginal and intervention contrasts."""
from p4712_panel import *
import json
def audit(tag):
    f=R/tag[0];chk=read(f/'audit.json')
    assert max(chk.values())<.005 and set(chk)=={'attn','local','replay','matched','back'}
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    for fn in ['sealed','done']:
        for name,digest in read(f/(fn+'.json')).items():assert sha(f/name)==digest,name
    sequence=['plan.json','train.npz','sealed.json','arms.npz','test.npz','single.npy','done.json']
    a0=[(f/k).stat().st_mtime_ns for k in sequence]
    assert all(b>a for a,b in zip(a0,a0[1:])),a0
    doc=read(R/(tag+'.json'))
    assert doc==make(tag,read(R/'groups.json')) and doc['model']==describe(tag)
    assert len({r['text']for r in doc['rows']+doc['bridge']})==2688
    rows=doc['rows'][FIT:]
    for j,r in enumerate(rows):
        other=rows[(j+640)%N]
        lex=rows[j^32]
        assert other['ids'][-11:]==r['ids'][-11:] and lex['ids'][-11]!=r['ids'][-11]
        assert other['group']==r['group']==lex['group']
    vals=np.load(f/'test.npz');train=np.load(f/'train.npz');arm=np.load(f/'arms.npz')
    pred=np.load(f/'sealed.npz');ctx=np.load(f/'test_source.npz')
    for data in [arm,vals,train,pred,ctx]:
        for key in data.files:assert np.isfinite(data[key]).all(),key
    assert len(arm.files)==26 and arm['trace'].shape==(N//2,12,8,3)
    errs={}
    def check(k,e,tol):
        errs[k]=float(np.abs(e).max());assert errs[k]<tol,(k,errs[k])
    ix=np.arange(N)
    check('antisymK',vals['K']+vals['K'][ix^8],1e-6)
    check('route',vals['H']-vals['V']-vals['route'],1e-6)
    probs=ctx['p'].astype(float);logodds=ctx['logit'].astype(float)-ctx['bg']
    check('softmax',probs-1/(1+np.exp(-logodds)),2e-5)
    check('update',vals['P']+probs-1/(1+np.exp(-logodds-vals['S'])),2e-5)
    proj=arm['trace']
    check('Cauchy',np.maximum(np.abs(proj[...,2])-proj[...,0]*proj[...,1],0)/(1+proj[...,0]*proj[...,1]),2e-5)
    # Independently reconstruct predictions on a deterministic subset using centered dual equations.
    ids=read(f/'labels.json')
    kernels=np.load(f/'maps.npz')
    take=np.arange(0,N,73)
    for i,k in enumerate(ids):
        if k in kernels:
            h=kernels[k].astype(float);A=h[:,:FIT]+.05*np.eye(FIT);Z=h[:,FIT+take]
            dc=np.linalg.solve(A,np.column_stack([np.ones(FIT),Z]))
            w=dc[:,1:]+dc[:,:1]*((1-dc[:,1:].sum(0))/dc[:,0].sum())
        elif k=='cell':w=(np.arange(FIT)[:,None]%32==take[None,:]%32)/TRAIN
        else:w=np.full((FIT,len(take)),1/FIT)
        for y in ['B','route','W','S','K','signed','P']:
            train_s=train[y].reshape(FIT,-1)[:,::19].astype(float)
            x=w.T@train_s
            yhat=pred[y][i,take].reshape(len(take),-1)[:,::19]
            check('kernel_'+k+'_'+y,(x-yhat)/(1+abs(x)),.0003)
    out=read(R/(tag+'_causal.json'))
    cal=np.load(f/'single.npy').reshape(TRAIN+TEST,3,2,11)[TRAIN:,:,0].argmax(-1)
    effects=[];nets=[]
    for g,(u,_,w) in enumerate(cal):
        if u==w:continue
        v=vals['B'][32*g:32*g+32].astype(float)
        contrast=lambda j:v[j,u]-v[j,w]
        effects.append(np.mean([contrast(h+6)-contrast(h+14)-contrast(h+2)+contrast(h+10)for h in [0,16]]))
        nets.extend([int(v[i].argmax()==u)-int(v[i].argmax()==w)for i in (6,22)])
    check('DID',out['diff']['main'][0]-np.mean(effects),1e-7)
    check('choice',out['net']['conflict'][0]-np.mean(nets),1e-7)
    sel=ix[(ix&4)>0]
    def edges(h):
        a,b=np.triu_indices(11,1)
        return h[:,a]-h[:,b]
    ref=edges(vals['H'][sel].astype(float)-vals['V'][sel])
    def sse(k):return ((edges(arm[k+'H'].astype(float)-arm[k+'V'])-ref)**2).sum()
    for k in ['noise','joint','same','frame','lex','swap','clamp']:
        check(k,1-sse(k)/sse('mid')-out['rescue'][k]['R'][0],.0001)
    assert len((R/(tag+'_cases.jsonl')).read_text('utf8').splitlines())==N
    write(R/(tag+'_audit.json'),dict(checks=errs,order=sequence,mtime=a0,n=len(nets),modelReplay=chk))
    print(tag,'OK',len(errs),max(errs.values()),max(chk.values()),flush=True)
if __name__=='__main__':
    old.verify(R/'seal.json')
    for tag in sys.argv[1:] or MODELS:audit(tag)
