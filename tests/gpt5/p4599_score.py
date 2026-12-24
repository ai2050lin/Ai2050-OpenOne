"""P4599 paired arm statistics and joint decompositions."""
from p4599_gpu import *
import math
bits=dict(selection=1,value=2,gate=4,up=8)
def stat(g,x,den):
    d=g.C@x
    signs=np.random.default_rng(4595).integers(0,2,(50000,len(d)))*2-1
    p=float((1+(abs(signs@d)>=abs(d.sum())-1.e-12).sum())/50001)
    return dict(gain=ratio(g,x,den),p=p)
def values(Y,natural):
    return {k:mse(y-natural)for k,y in Y.items()}
def phi99(loss):
    z={}
    for name,k in bits.items():
        z[name]=sum((loss['f'+str(s)]-loss['f'+str(s|k)])/(4*math.comb(3,s.bit_count())) for s in range(16)if not s&k)
    need(abs(sum(z.values())-(loss['f0']-loss['f15'])).max()<1e-7,'Shapley')
    return z
def explain(Y,natural,families,main=True):
    g=Family(families)
    y={k:Y[j]for j,k in enumerate(arms)}
    err=values(y,natural);base=err['f0']
    if main:need(g.avg(base)>.001,'denominator')
    summary={}
    for name,E in err.items():
        hit=y[name].argmax(-1)==natural.argmax(-1)
        summary[name]=dict(mse=g.avg(E),damage=ratio(g,E,base),recovery=ratio(g,base-E,base),top=g.ci(hit.mean(1)),both=int(hit.all(1).sum()))
    phi=phi99(err)
    test={k:{}for k in ['source','phi','joint','edge','prediction']}
    for k,bit in bits.items():
        test['source']['remove'+k]=stat(g,err['f'+str(15-bit)]-err['f15'],base)
        test['source']['rescue'+k]=stat(g,base-err['f'+str(bit)],base)
        test['phi'][k]=stat(g,phi[k],base)
    joint={}
    for key,start,nm,q in [('actual','f0','restoreName','restoreQ'),('fixedMean','avgBoth','avgQ','avgName')]:
        e=err[start];en=err[nm];eq=err[q]
        residual=y[nm]+y[q]-y[start]-natural
        joint[key]=dict(name=ratio(g,e-en,e),question=ratio(g,e-eq,e),overlap=ratio(g,e-en-eq,e),
                        vectorError=ratio(g,mse(residual),e),
                        absoluteResidual=g.ci(abs(residual).mean((1,2))),residualByColor=[g.ci(residual[:,:,j].mean(1))for j in range(11)])
        if key=='actual':
            for label,value in [('name',e-en),('question',e-eq),('nameMinusQ',eq-en),('overlap',e-en-eq)]:
                test['joint'][label]=stat(g,value,base)
    for k in ['past','read','both']:test['edge'][k]=stat(g,err[k]-err['f15'],base)
    test['edge']['pastMinusRead']=stat(g,err['past']-err['read'],base)
    pred={}
    for k in ['avgName','local','fixed','shuffled','dynamic','direct']:
        pred[k]=reg(g,err[k],err['avgName'])
        if k not in ['dynamic','direct']:test['prediction'][k]=stat(g,err[k]-err['dynamic'],err['avgName'])
    for info in test.values():holm(info)
    # Report individual direction signs, not just the score summed over both.
    directional={k:[reg(g,mse(y[k][:,j]-natural[:,j]),mse(y['f0'][:,j]-natural[:,j])) for j in range(2)]for k in ['restoreName','restoreQ','dynamic']}
    return dict(n=len(families),families=g.n,arms=summary,tests=test,joint=joint,prediction=pred,directions=directional)
def read(tag):
    dr=valid99(tag);z=np.load(dr/'readout.npz')
    need(z['arms'].tolist()==arms and max(jsonread(dr/'checks.json').values())<.0005,'valid')
    rr=material();fam=np.array([r['family']for r in rr[::2]])
    labels=np.array([r['gold']for r in rr]).reshape(-1,2)
    return dr,z,rr,fam,labels
def score(tag):
    dr,z,rr,fam,gold=read(tag)
    y=center(z['y40']);nat=center(z['nat40'])
    pred=nat.argmax(-1)
    main=np.arange(len(fam))<345
    fact=(pred==gold).all(1)&main
    masks=dict(main=main,same=~main,facts=fact,disagree=(pred[:,0]!=pred[:,1])&main)
    out=dict(behavior={k:dict(pairs=int(m.sum()),accuracy=float((pred[m]==gold[m]).mean()),different=int((pred[m,0]!=pred[m,1]).sum())) for k,m in masks.items()if m.any()},checks=jsonread(dr/'checks.json'))
    for k,m in masks.items():
        if m.any():out[k]=explain(y[:,m],nat[m],fam[m],k=='main')
    e=values(dict(zip(arms,y)),nat)
    np.savez(D/'errors.npz',**e)
    ex=[]
    for q,r in enumerate(rr[::2]):
        u=rr[2*q+1];a,h=gold[q]
        rows=np.concatenate([nat[q,None],y[:,q]])
        ex.append(dict(pair=q,family=fam[q],names=[r['name'],u['name']],labels=[HUES[a],HUES[h]],fact=bool(fact[q]),
                    tops=[[HUES[j]for j in z0]for z0 in rows.argmax(-1)],gap=(rows[:,:,a]-rows[:,:,h]).tolist()if main[q]else None))
    save(D/'examples.json',dict(order=['true']+arms,cases=ex))
    save(D/'result.json',out)
    print(out['behavior'])
    for k,row in out['main']['tests'].items():
        print(k,[(key,round(v['gain'][0],4),v['pass'])for key,v in row.items()],flush=True)
if __name__=='__main__':score(sys.argv[-1])
