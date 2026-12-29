from p4728_forecast import *
prev28=R
R=P/'p4729'
left,right=np.array(pairs4).T
def pair(y):
    return y[:,left],y[:,right]
def kernel(v):
    a,b=pair(v.reshape(-1,4,v.shape[-1]))
    d=unit((a-b).reshape(-1,v.shape[-1]))
    m=unit((a+b).reshape(-1,v.shape[-1]))
    return (d@d.T)*(.8+.2*(m@m.T))
def solve(K,Y):
    n=len(Y)
    return K[n:,:n]@np.linalg.solve(K[:n,:n]+.75*np.eye(n),Y.reshape(n,-1))
def forecast(pool,last,tail,training,k):
    # plants in group-major order, then two questions (scientific names)
    def byq(v):return v.reshape(len(v)//2,2,-1)
    P0,L,T=map(byq,(pool,last,tail))
    K=(kernel(P0[:,0])+kernel(L[:,0]))/2
    if k:K=(K+(kernel(T[:,0])+kernel(T[:,1]))/2)/2
    return solve(K,training).reshape(-1,4,30)
