"""P4559. Score reciprocal mid-block clamps and cross-prefix identity on the original same targets."""
from p4559_middle import *
from p4558_depth import angle
def run(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];a,b=np.array([r['ids'] for r in pairs]).T
    v=field('middle');raw=v['score'];s=center(raw[...,:11].astype(float))
    nat=center(p58.field('joint')['score'][...,0,:11].astype(float))
    top=classify(raw[...,:11]);gold=np.array([v['gold']for v in sub]);nat0=classify(nat)
    results=[];cases=[];hues=[];layers=[];energy=[]
    for g,i,agg in sets(sub):
        truth=gold[i,None,None];valid=nat0[i]==truth
        for j,key in enumerate(ARMS):
            y=top[i,...,j];ok=y==truth
            hues.append(dict(**g,arm=key,prompts=y.size,correct=int(ok.sum()),all4=int(ok.all((1,2)).sum()),
                damaged=int((valid&~ok).sum()),rescued=int((valid&ok&(top[i,...,0]!=truth)).sum())))
        amp=v['size'].astype(float).reshape(12,len(sub),4,4)
        for k in range(12):
            A,M,AM,N=amp[k,i].mean(1).T
            energy.append(add(dict(**g,block=k+8),agg,dict(A=A,M=M,AM=AM,total=N),dict(ratio=(M,A))))
    for mode in ['contrast','mean']:
        z=s[a]-s[b] if mode=='contrast'else (s[a]+s[b])/2
        f=nat[a]-nat[b] if mode=='contrast'else (nat[a]+nat[b])/2
        errF=sq(z-f[:,:,:,None]);errC=sq(z-z[:,:,:,0:1]);errR=sq(z-z[:,:,:,1:2])
        den=errC[...,1]
        for g,i,agg in sets(pairs):
            for form,sl in FORMS:
                def avg(x):return x[i,:,sl].mean((1,2)).T
                ef=avg(errF);base=avg(den)
                for side,source,start,e in [('CtoR',0,2,avg(errR)),('RtoC',1,5,avg(errC))]:
                    ai,mi,bi=start,start+1,start+2
                    for j in [source,ai,mi,bi]:
                        results.append(add(dict(**g,direction=side,arm=ARMS[j],metric=mode,form=form),agg,dict(error=e[j]),
                            dict(G=(base-e[j],base),natural=(ef[0]-ef[j],ef[0]),MoverA=(e[ai]-e[mi],base),bothOverM=(e[mi]-e[bi],base))))
        if mode=='contrast':
            for j,r in enumerate(sub):
                if r['code']not in ['CAVE8','SIDI2','SACA8','TRCE9','LIPR']:continue
                ix=(a==j)|(b==j)
                for k,h in enumerate(ARMS):
                    e=errR if k in [0,2,3,4]else errC
                    cases.append(dict(code=r['code'],arm=h,gold=r['gold'],top=top[j,...,k].tolist(),
                        G=1-e[ix,...,k].sum()/den[ix].sum()))
    L=np.full((len(sub),len(sub)),-1,int);L[tuple(v['edges'].T)]=np.arange(len(v['edges']))
    scores={}
    for l in [8,10,12,14,16,18,20,24,28,32,36]:
        Z=v['g'+str(l)].astype(float);scores['h'+str(l)]=np.stack([angle(h,L,a,b)for h in Z])
        y=scores['h'+str(l)][:,:,[1,2]]
        for g,i,agg in sets(pairs):
            hit=score49(y[:,i]).mean(2)
            for j in range(len(Z)):
                layers.append(add(dict(**g,l=l,arm=ARMS[j]),agg,dict(hit=hit[j],cos=y[j,i].mean(1),vsC=hit[j]-hit[0],vsR=hit[j]-hit[1]),{}))
    for k,rows in [('paths',results),('behavior',hues),('examples',cases),('layers',layers),('energy',energy)]:
        check41(d,k+'.csv',rows,store)
    pack(d,'stats.npz',dict(top=top,**scores),store)
if __name__=='__main__':
    spec=dict(SPEC,metric="P4558 primary 356 pairs, mean squared error in centered 11-hue A-B or mean, before averaging two frame directions and registers. G versus opposite C or R, natural relative to C, paired retention. Opposite prefix name pairing signs and continuous cosine separate. Measured A/M energy is unbalanced.")
    calc(protocol('effects',spec,['effects','middle'],['middle']),run)
