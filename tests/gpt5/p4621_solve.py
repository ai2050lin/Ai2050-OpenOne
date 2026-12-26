from p4620_solve import *
C=P/'p4621'
def ready(tag):
    p=C/tag
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    return p
def rules(z,r,single,b):
    rows=[]
    def add(typ,j,sign=1,target=False):
        k=z*28+typ*4+j
        margin=b[k]*sign
        req=3-margin if target else min(2,max(0,margin*.5))-max(0,margin)
        rows.append((int(k),sign,req,1 if target else 4))
    for j in [r]if single else [r,r+2]:
        add(0,j,target=True);add(1,j,target=True)
        add(0,j^1,-1);add(2,j^1)
    for j in range(2 if single else 4):
        add(3,j);add(6,j);add(4,j)
    return rows
def external(pool,changes,b,i):
    risks=[]
    for n in pool:
        for j in range(4):
            row=(n-50)*28+j
            options=[(row+8,1)]
            if new[n]==new[i]:options.append((row,-1))
            pick=[]
            for k,sign in options:
                m=b[k]*sign;req=float(min(2,max(0,m*.5))-max(0,m))
                pick.append((sign*changes[k]-req,(k,sign,req,4)))
            risks.append(min(pick))
    return [obj for _,obj in sorted(risks)[:8]]
def project(rows,K,cap):
    ix,sign,req,p=map(np.array,zip(*rows))
    gram=K[np.ix_(ix,ix)]
    e,v=np.linalg.eigh(gram)
    assert min(e)>-1.e-5*e[-1]
    keep=e>e[-1]*1.e-6
    H=v[:,keep]*np.sqrt(e[keep])
    A=H*sign[:,None]
    def loss(x):
        gap=np.minimum(A@x-req,0);a=p*gap
        return (a@gap+.03*x@x)/100,(2*a@A+.06*x)/100
    out=minimize(loss,np.zeros(H.shape[1]),jac=True,method='SLSQP',constraints=dict(type='ineq',fun=lambda x:cap**2-x@x,jac=lambda x:-2*x),options=dict(ftol=1e-10,maxiter=500))
    assert out.success,out.message
    weights=np.zeros(len(K));weights[ix]=(v[:,keep]/np.sqrt(e[keep]))@out.x
    n2=weights[ix]@gram@weights[ix]
    assert abs(n2-out.x@out.x)<.00001
    return weights,[float(n2**.5),float(e.min()),int(keep.sum()),float(abs(gram-H@H.T).max())]
def main():
    check_write(C,1<<24)
    assert not (C/'edits.npz').exists()
    K=np.load(ready('kernel1')/'bank.npz')['K']
    prev=np.load(B/'solver.npz')
    b=prev['base'].flatten()
    plan=read(C/'panel.json')
    W=np.zeros((3,len(test),2,1428))
    report=[];queries=[]
    for z,i in enumerate(test):
        assert i==plan[z]['index']
        ext=plan[z]['hold'];pool=plan[z]['pool']
        assert not set(families[ext])&set(families[pool])and families[i]not in families[ext]
        ids=[]
        for j,k in enumerate(ext):
            ids.extend([12*(k-50)+r for r in [0,1,2,3,4+(z+j)%4,8+(z+j+1)%4]])
        queries.append(ids)
        for r in range(2):
            local=prev['coeff'][2,z,r]
            W[0,z,r,28*z:28*z+28]=local
            W[1,z,r],single=project(rules(z,r,True,b),K,2.)
            assert all(k%4<2 and k//28==z for k in np.flatnonzero(W[1,z,r]))
            add=external(pool,local@K[28*z:28*z+28],b,i)
            W[2,z,r],expand=project(rules(z,r,False,b)+add,K,prev['caps'][z,r])
            assert not set((np.flatnonzero(W[2,z,r])//28)+50)&set(ext)
            report.append(dict(pair=int(i),r=r,extra=add,single=single,expand=expand))
    for j in range(3):
        print(j,np.sqrt(((W[j]@K)*W[j]).sum(-1)).mean())
    write(C/'constraints.json',report)
    np.savez(C/'edits.npz',weights=W,derivative=W@K,queries=queries)
if __name__=='__main__':main()
