"""Exploratory single-query prediction using only four name positions, relative orientation and a six-site classifier."""
from p4706_selector import *
def evaluate(tag):
    root=R/tag[0]
    doc=read(R/f'{tag}.json')
    old=doc['train'];test=doc['rows']
    def order(rows):return np.array([1 if v['lo']<v['reflo']else -1 for v in rows])
    y=response(np.load(prev05/tag[0]/'train.npz'))[:,:11]
    z=deriv(np.load(root/'test.npz'),'S')
    truth=np.array([1 if x['chosen']else -1 for x in test])
    signtrain=np.array([1 if x['chosen']else -1 for x in old])
    readout=np.load(R/f'{tag}_transfer.npz')
    prev=np.load(R/f'{tag}_selector.npz')
    data={};save={}
    for k in [0,8,14]:
        gram=np.load(root/f'g{k}.npy',mmap_mode='r')
        name=scale(gram[:4].mean(0,dtype=float))+scale(gram[11:].mean(0,dtype=float))
        direct=solve(name,y)
        def apply(s):
            x=name*signtrain[:,None]*np.r_[signtrain,s][None,:]
            return solve(x,y)
        s=readout['singleNone'+str(k)][:512]
        signed=np.sign(np.where(abs(s)<1e-8,0,s))*order(test)
        pred=apply(signed)
        upper=apply(truth)
        assert np.allclose(upper,prev['exact'+str(k)])
        assert np.allclose(direct,prev['constant'+str(k)])
        save[str(k)]=pred
        den=total(sq(z-y.mean(0)))
        def r(p):return 1-total(sq(z-p))/den
        data[k]=dict(R=r(pred),gap=r(pred)-r(direct),exactGap=r(pred)-r(upper),exact=r(upper))
    result={str(k):{key:ci(val)for key,val in v.items()}|{'vs0':ci(v['R']-data[0]['R'])}for k,v in data.items()}
    write(R/f'{tag}_one.json',result)
    np.savez(R/f'{tag}_one.npz',**save)
    print(tag,[(k,round(x['R'][0],4),round(x['gap'][1],4))for k,x in result.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
