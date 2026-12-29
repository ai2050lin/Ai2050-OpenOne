"""Post hoc diagnostics only. Hold the predicted slope and change one part of D."""
from p4741_score import *
def work(tag):
    d=R/tag;doc=read(R/(tag+'.json'));rows=doc['rows'];e=np.load(d/'early.npz');m=np.load(d/'map.npz')
    L=dict(zip(read(d/'arms.json'),center(np.load(d/'scores.npz')['logits'][:,128:].astype(float))))
    L['plus']=L['D+'];L['minus']=L['D-']
    h=float(m['half']);D=L['D'];S=(L['plus']-L['minus'])/(2*h)
    p=e['p14'];x=p[:,:11];s=p[:,11:22];i=np.arange(len(D))
    def reorder(values,names):
        return np.take_along_axis(np.sort(values)[:,::-1],np.argsort(rank(names),axis=1),axis=1)
    truth,pre,eval1=thresholds(L,D,S,h)
    def gap(q):return np.diff(np.sort(q)[:,-2:],axis=1).ravel()
    def stats(q):
        a=eval1(pre(q,s),i>=0)
        return {k:a[k]for k in ['strict','false','mse','thirdHit']}
    o={k:stats(a)for k,a in dict(raw=x,realOrder=reorder(x,D),realSpacing=reorder(D,x),realD=D).items()}
    o['margins']=[float(np.median(gap(a)))for a in (D,x)]
    o['first2']=[int((rank(x)[:,:n]==rank(D)[:,:n]).all(1).sum())for n in [1,2,3]]
    o['subset']={}
    gold=np.array([r['gold']for r in rows])
    def both(v):return (v==gold).reshape(-1,4).all(1)
    good=both(top(L['nat']))
    same=gold[::4]==gold[2::4]
    def delta(a):
        z=a.reshape(320,2,2,11)
        return z[:,0,1]-z[:,0,0]-z[:,1,1]+z[:,1,0]
    T=delta(S)
    U=((L['shared+']-L['shared-'])/(2*h)-S).reshape(320,2,2,11)
    y=((U[:,0,0]-U[:,0,1])-(U[:,1,0]-U[:,1,1]))*.5
    for k,j in dict(all=good|~good,same=same,different=~same,sameKnown=same&good,diffKnown=~same&good).items():
        o['subset'][k]=dict(pairs=int(j.sum()),operation=skill(T[j],y[j]),early=[skill(T[j],delta(e['p'+l][:,11:22])[j])for l in ['0','8','14']])
    write(R/(tag+'_boundary.json'),o);print(tag,o['realOrder'],o['realSpacing'],o['margins'],o['first2'],o['subset']['same'],o['subset']['sameKnown'])
if __name__=='__main__':
    for tag in MODELS:work(tag)
