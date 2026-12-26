from p4622_base import *
@t.no_grad()
def run():
    X,D,h=source5();del D,h
    d=valid('bank1')
    raw=t.from_numpy(np.load(d/'grad.npy')).cuda()
    other=np.load(d/'full.npz')['labels'].reshape(204,10,2)[:,:,1]
    def pick(k):return raw[t.arange(204),np.argmax(other==k[:,None],1)]*t.tensor((other==k[:,None]).any(1),device='cuda')[:,None,None]
    pp=pick(g[test].repeat(4))-pick(np.full(204,7))
    del raw
    wc=np.load(C/'edits.npz')['weights'][1]
    K=np.load(C/'kernel1/bank.npz')['K']
    km=wc@K@wc.transpose(0,2,1)
    a=np.load(valid('bind1')/'learn.npz')['gram']
    kp=[]
    for z in range(51):
        x=X[12*z:12*z+2];p=pp[z*4:z*4+2]
        G=gram(x,p,x,p).cpu().numpy()
        n=np.sqrt(G.diagonal());scale=np.minimum(6/n**2,2/n)
        kp.append(G*np.outer(scale,scale))
        if z%10==0:s.log('geometry '+str(z),10+z)
    results={};f=np.load(U/'transfer.npz')
    for c,(G,k) in enumerate([(km,'main'),(np.stack(kp),'purple')]):
        n=np.sqrt(G.diagonal(axis1=1,axis2=2))
        err=float(abs(n-a[:,c,:,1]).max());assert err<.002,err
        cos=G[:,0,1]/n.prod(-1)
        share=.5-G[:,0,1]/(n**2).sum(1)
        m=f[k+'_margin']
        b=m[:,1]-m[:,0];sel=b[:,:,2]-b[:,:,3]
        sym=sel.mean(1);asym=(sel[:,0]-sel[:,1])/2
        results[k]=dict(error=err,cos=ci(cos,test),p=np.quantile(cos,[.1,.5,.9]).tolist(),fraction=ci(share,test),sym=ci(sym,test),symAbs=ci(abs(sym),test),asymAbs=ci(abs(asym),test))
        print(k,results[k])
    write(s.out/'result.json',results)
if __name__=='__main__':start(run)
