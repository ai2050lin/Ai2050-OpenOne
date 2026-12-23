"""Two-way window dependence and query crossover on the same questions as the early perturbation."""
from p4558_joint import *
FORMS=[('both',slice(None)),('common',slice(0,1)),('scientific',slice(1,2))]
def split(rows,keep):
    ix=np.flatnonzero(keep)
    if len(ix):
        for g,i,agg in sets([rows[j]for j in ix]):yield g,ix[i],agg
def analysis(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];ij=np.array([r['ids']for r in pairs]);a,b=ij.T
    raw=field('joint')['score'];u=center(raw[...,:11].astype(float));v=u[a]-u[b]
    top=classify(raw[...,:11]);truth=np.array([v['gold']for v in sub])
    diff=(raw[...,[1,9],:]!=raw[...,[2,10],:]).any(-1)
    clean=~diff[ij].any((1,2,3,4))
    require(clean.mean()>.60,'sham integrity')
    results=[];inter=[];answers=[];cases=[]
    for g,i,agg in sets(sub):
        for j,key in enumerate(['F']+[k+'_'+z for k in ['C','R']for z in ARMS]):
            pt=top[i,...,j];ok=pt==truth[i,None,None]
            nat=top[i,...,0]==truth[i,None,None]
            bad=nat&(top[i,...,1]!=truth[i,None,None])
            answers.append(dict(**g,arm=key,prompts=pt.size,correct=int(ok.sum()),all4=int(ok.all((1,2)).sum()),
                 flip=int((pt!=top[i,...,0]).sum()),broken=int(bad.sum()),back=int((ok&bad).sum()),lost=int((nat&~ok).sum())))
    for label,keep in [('all',np.ones(len(ij),bool)),('clean',clean)]:
        for g,i,agg in split(pairs,keep):
            for form,sl in FORMS:
                x=v[i,:,sl]
                def mean(y):return sq(y).mean((1,2))
                meta=dict(**g,sample=label,form=form)
                F,C,R=x[:,:,:,0],x[:,:,:,1],x[:,:,:,9]
                target=R-C;switch=x[:,:,:,16]-x[:,:,:,8]
                norm=mean(target);den=mean(F-C)
                def cross(y,z):return mean(y-y[:,::-1]),mean(z-y[:,::-1])
                def gain(y,z):
                    base,now=cross(y,z)
                    return base-now,base
                inter.append(add(dict(**meta),agg,dict(energy=norm),dict(R=(den-mean(R-F),den),focus=gain(target,switch),
                      Cquery=gain(C,x[:,:,:,8]),Rquery=gain(R,x[:,:,:,16]),relative=(mean(target-target[:,::-1]),norm))))
                for base,tar,col in [('CtoR',R,1),('RtoC',C,9)]:
                    err=sq(x[:,:,:,col:col+8]-tar[:,:,:,None]).mean((1,2)).T
                    for j,key in enumerate(ARMS):
                        p=x[:,:,:,col+j]
                        results.append(add(dict(**meta,direction=base,arm=key),agg,dict(err=err[j]),dict(
                            route=(norm-err[j],norm),natural=(den-mean(p-F),den),
                            bothLate=(err[2]-err[4],norm),valueAdv=(err[5]-err[6],norm))))
    for i,r in enumerate(sub):
        if r['code']not in ['CAVE8','SIDI2','SACA8','TRCE9','LIPR']:continue
        x=v[(ij==i).any(1)]
        def loss(j,k):return sq(x[:,:,:,j]-x[:,:,:,k]).sum()
        for j,key in enumerate(['F']+[k+'_'+z for k in ['C','R']for z in ARMS]):
            cases.append(dict(code=r['code'],gold=r['gold'],arm=key,top=top[i,...,j].tolist(),
                towardR=1-loss(j,9)/loss(1,9),towardC=1-loss(j,1)/loss(9,1),natural=1-loss(j,0)/loss(1,0)))
    for k,rows in [('paths',results),('context',inter),('behavior',answers),('examples',cases)]:check41(d,k+'.csv',rows,store)
    pack(d,'check.npz',dict(top=top,sham=diff,clean=clean),store)
if __name__=='__main__':
    spec=dict(SPEC,metrics="Contrasts A-B centered in eleven hue scores, square before mean over prefixes and form, then equal-genus ratio. Groute 1-MSE to other trajectory divided by MSE C vs R, Gnatural relative to C error vs F. Opposite query effect on R-C measured against natural across-prefix change in this R-C contrast. Pointwise 95% intervals from whole families. Report removing entire pairs with any 15-field self-clamp drift in either arm.")
    calc(protocol('measure',spec,['measure','joint'],['joint']),analysis)
