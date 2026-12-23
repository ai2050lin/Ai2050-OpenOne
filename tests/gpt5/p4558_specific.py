"""Matched cross-register rescue versus wrong plant. Measure direction and absolute output error separately."""
from p4558_measure import split,FORMS
from p4558_donors import *
def run(d,store):
    pairs=read(D/'materials/local/pairs.json');sub=doc()['subjects'];ij=np.array([p['ids']for p in pairs])
    data=field('donors');s=data['score'];y=center(s[...,:11].astype(float))
    ref=center(field('joint')['score'][ij,...,:11].astype(float))
    F,C,R=[ref[...,i,:]for i in [0,1,9]]
    dose=data['dose'];quant=(dose[...,1]-dose[...,2]).max()
    require(np.allclose(dose[:,:,0:4,:,1],dose[:,:,4:,:,1],rtol=0,atol=1.e-7),'owners')
    require(np.allclose(dose[:,:,[0,1,4,5],:,1],dose[:,:,[2,3,6,7],:,1],rtol=0,atol=1.e-7),'prefix')
    require(np.array_equal(y[...,0,:],C),'native')
    out=[];cases=[];answers=[]
    top=classify(s[...,:11]);gold=np.array([v['gold']for v in sub])[ij]
    plain=np.array([v['plain']for v in pairs])
    clean=field('measure','check')['sham'];good=~clean[ij].any((1,2,3,4))
    for section,keep in [('all',np.ones(len(pairs),bool)),('plain',plain),('clean',plain&good)]:
        for g,i,agg in split(pairs,keep):
            for j,key in enumerate(ARMS):
                ok=top[i,...,j]==gold[i,:,None,None]
                answers.append(dict(**g,sample=section,arm=key,correct=int(ok.sum()),count=ok.size,
                    all8=int(ok.all((1,2,3)).sum()),flip=int((top[i,...,j]!=top[i,...,0]).sum())))
            for form,sl in FORMS:
                for mode in ['contrast','absolute']:
                    def view(z):
                        a=z[i,:,:,sl]
                        return a[:,0:1]-a[:,1:2] if mode=='contrast' else a
                    z=view(y)
                    def errors(u):
                        return sq(z-view(u)[...,None,:]).mean((1,2,3)).T
                    e=errors(R);f=errors(F)
                    norm=e[0]
                    terms={key:(e[b]-e[a],norm)for key,a,b in [('sameAdv',1,2),('aliasAdv',3,4),('crossAdv',5,6),('posAdv',3,7),('frameAdv',3,5)]}
                    terms.update(aliasF=(f[4]-f[3],f[0]),crossF=(f[6]-f[5],f[0]))
                    for j,key in enumerate(ARMS):
                        r=dict(**g,sample=section,form=form,mode=mode,arm=key)
                        out.append(add(r,agg,dict(error=e[j]),dict(**terms,G=(norm-e[j],norm),natural=(f[0]-f[j],f[0]))))
    def gap(x):return x[:,0]-x[:,1]
    err=sq(gap(y)-gap(R)[...,None,:]).sum((1,2))
    for code in ['CAVE8','SIDI2','LIPR','TRCE9','SACA8']:
        q=np.array([code in r['code']for r in pairs])&plain
        for j,h in enumerate(ARMS):
            if not q.any():continue
            idx=np.flatnonzero(q)
            val=top[idx,[pairs[k]['code'].index(code)for k in idx],:,:,j]
            cases.append(dict(code=code,arm=h,n=len(idx),G=1-err[idx,j].sum()/err[idx,0].sum(),modes=val.tolist()))
    for name,rows in [('results',out),('answers',answers),('cases',cases)]:check41(d,name+'.csv',rows,store)
    pack(d,'truth.npz',dict(top=top,error=err,clean=good),store)
if __name__=='__main__':
    spec=dict(SPEC,metric="Primary same gold matched pair R contrast, G=1-SSE/recipient SSE. Paired differences vs wrong plant. Secondary natural F, absolute owner scores, no spelling overlap and dropping joint sham changes. Decision in donor plan. Answers counted per prompt occurrence in pair, NOT as distinct plants.")
    calc(protocol('specific',spec,['specific','donors','measure','joint'],['donors','joint','measure','materials']),run)
