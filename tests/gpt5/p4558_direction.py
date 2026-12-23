"""Where can a swapped name help? Decompose common and differential output errors without rerunning GPU."""
from p4558_donors import *
from p4558_measure import split,FORMS
def run(d,store):
    mat=read(D/'materials/local/pairs.json');ids=np.array([u['ids']for u in mat]);ref=field('joint')['score']
    x=center(field('donors')['score'][...,:11].astype(float))
    y=center(ref[ids,...,9,:11].astype(float))
    delta=x-x[...,0:1,:];goal=y-x[...,0,:];out=[]
    def avg(x):return x.mean(1)
    def half(x):return .5*(x[:,0]-x[:,1])
    def parts(zz,u):
        t=sq(u);a=sq(zz);b=(zz*u[...,None,:]).sum(-1)
        return t,a,b
    c,p=parts(avg(delta),avg(goal)),parts(half(delta),half(goal))
    for f,h in zip(parts(delta,goal),zip(c,p)):
        require(np.allclose(f.mean(1),h[0]+h[1],rtol=1.e-10,atol=1.e-12),'orthogonal accounting')
    for label,(t,a,b)in [('mean',c),('contrast',p)]:
        for g,i,agg in split(mat,np.ones(len(mat),bool)):
            for form,sl in FORMS:
                den=t[i,:,sl].mean((1,2));total=(c[0]+p[0])[i,:,sl].mean((1,2))
                A=a[i,:,sl].mean((1,2)).T;B=b[i,:,sl].mean((1,2)).T
                for j,key in enumerate(ARMS[1:],1):
                    dot=B[j];energy=A[j];cos=b[i,:,sl,j]/np.sqrt(a[i,:,sl,j]*t[i,:,sl]).clip(1.e-16)
                    row=add(dict(**g,form=form,component=label,arm=key),agg,
                        dict(cos=cos.mean((1,2)),positive=(cos>0).mean((1,2))),dict(
                        projection=(dot,den),power=(energy,den),weight=(den,total),G=(2*dot-energy,den),
                        quarter=(.5*dot-.0625*energy,den),gap=(2*(B[3]-B[4])-A[3]+A[4],den)))
                    slope=max(0,min(1,row['projection']/row['power'])) if row['power'] else 0
                    row.update(best=slope,ceiling=2*slope*row['projection']-slope**2*row['power'])
                    out.append(row)
    check41(d,'components.csv',out,store)
    pack(d,'geometry.npz',dict(meanT=c[0],meanA=c[1],meanB=c[2],diffT=p[0],diffA=p[1],diffB=p[2]),store)
if __name__=='__main__':
    spec=dict(SPEC,method="Exploratory after seeing negative absolute contrast recovery. Pair mean and half difference decomposition in centered 11-color outputs. Report target energy share, projection (dot/goal^2), relative energy, cosine and G of actual model. Also output-only rescaling: 1/4 and in-sample optimal single scalar in [0,1], never interpreted as causal effects of a change in dose in a nonlinear network. Different plants can have similar colors. No new independent evidence.")
    calc(protocol('direction',spec,['direction','donors','measure','joint'],['owner','joint','donors','materials']),run)
