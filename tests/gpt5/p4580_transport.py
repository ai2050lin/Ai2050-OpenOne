"""Locked cross-template transport vs simple response-direction shrinkage."""
from p4580_piece import *
def transport(f):
    # Out-of-template test. Old genus training, new genus tests. No opposite outcome at fit.
    other=1-f
    def avg(t):
        return np.stack([mean(t[:L][pos[:L]==j]) if (pos[:L]==j).any() else mean(t[:L])for j in range(11)])
    def response(frame):
        v=take('V',frame).reshape(len(rid),2,-1)
        return np.concatenate([v[:,0],pair(v)],1)
    def cat(a,b):return np.concatenate([a[:L],b[L:]])
    def gram(z):
        z=z-mean(z[:L])
        z/=np.linalg.norm(z,axis=1,keepdims=True).clip(min=1e-7)
        return z@z[:L].T
    def read(s):
        def get(k):
            x=take('x'+str(s),k)
            return pair(x[:,:,:-1]/x[:,:,-1:])
        return cat(get(f),get(other))
    def tbl(v):
        arr=np.zeros((N,v.shape[1]))
        np.add.at(arr,rid[L:]//4,v)
        return boot(arr,splits['new'])
    y=cat(response(f),response(other))
    base=avg(y)[pos]
    savepoint={}
    hist=[]
    for m in ['own','joint','h8','h8minusE','h8plusPast']:
        if m=='own':
            ids,e=embed()
            own,history,_=design(e,pos)
            r=gram(own)
            k=r
        if m=='joint':
            t=gram(history);k=(r+t+r*t)/3
        if m=='h8':
            h=cat(h8(f,0),h8(other,0))
            q=gram(h);k=q
        if m=='h8minusE':k=gram(h-e)
        if m=='h8plusPast':k=(q+t+q*t)/3
        beta=la.solve(k[:L]+np.eye(L,dtype='f4'),y[:L]-base[:L],assume_a='pos')
        pred=k[L:]@beta+base[L:]
        def error(x):return ((x.reshape(-1,2,1024).astype('f8'))**2).sum(2)
        if not hist:hist.append(error(base[L:]-y[L:]))
        hist.append(error(pred-y[L:]))
        savepoint[m]=ci(1-tbl(hist[-1])/tbl(hist[0]))
    target=y[:,1024:]
    for s in (16,40):
        z=read(s)
        alpha=dot(z[:L],target[:L]).sum(0)/norm(z[:L]).sum(0)
        # Same head group, one scalar. Requires both streams so only compare with paired control.
        pred=z[L:].reshape(-1,8,128)*alpha[:,None]
        savepoint[f'scale{s}']=dict(alpha=alpha.tolist(),r=ci(1-tbl(norm(pred.reshape(-1,1024)-target[L:]).sum(1,keepdims=True))/tbl(norm(target[L:]).sum(1,keepdims=True))))
    print(f,[(k,np.round(np.array(v)[:,0],3).tolist()if type(v)==list else v['r'])for k,v in savepoint.items()])
    save80(f'transport{f}.json',savepoint)
if __name__=='__main__':transport(int(sys.argv[-1]))
