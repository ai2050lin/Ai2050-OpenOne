"""QKV factorial effects under matched sources and paired same-KV sibling controls."""
from p4580_stats import *
from p4580_predict import feat
def relative(f):
    x,h,mag,dif,red,by=detail(f)
    h=h[:,:,:3]
    arms=np.concatenate([np.zeros_like(by[:,:,:3,:1]),by[:,:,:3]],3)
    sib=(h[:,:,:,None]//5==h[:,:,None,:]//5).sum(3)>1
    kept=sib.sum(2)==2
    def eval_one(vals,sel):
        q=boot(ag(vals*sel[:,:,None]),splits['all']).reshape(4001,2,-1)
        scale=boot(ag(dif*sel[:,:,None]),splits['all']).reshape(4001,2,1)
        return np.array(ci((q/scale).reshape(4001,-1))).reshape(2,-1,3).tolist()
    margin={}
    both=np.ones_like(kept)
    for tag,z in [('all',red[:,:,:8]),('balanced',arms.mean(2)),('max',np.concatenate([np.zeros_like(dif),by[:,:,3]],-1))]:
        tmp={}
        for j,lab in [(1,'Q'),(2,'K'),(4,'V')]:
            src=np.array([a for a in range(8)if not (a&j)])
            tmp[lab]=dict(bases=[names[k]for k in src],gain=eval_one(z[:,:,src+j]-z[:,:,src],both))
        margin[tag]=tmp
    # Absolute within-row difference of isolated effects, same KV source vs matched third head.
    vals=np.sort(np.where(sib,np.arange(3),3),axis=2).clip(max=2)
    i,j=gather(arms,vals[:,:,0]),gather(arms,vals[:,:,1])
    k=gather(arms,(~sib).argmax(-1))
    gap=abs(i-j)-.5*(abs(i-k)+abs(j-k))
    same=eval_one(gap,kept)
    # Cross-form diagnostic after genus centering. Macro by species, chance 1/n; no guarantee against spelling.
    z=feat(f)
    z['embedding']=np.load(A/'input.npz')['emb']
    results={}
    for key in ('embedding','name8','terminal','whole','weighted'):
        y=z[key].reshape(N,2,2,-1).mean(2).astype(float)
        v=np.zeros((N,4))
        for g in np.unique(gen[142:]):
            loc=np.flatnonzero(gen==g)
            n=len(loc)
            if n<3:continue
            a=y[loc]-mean(y[loc])
            a/=np.linalg.norm(a,axis=-1,keepdims=True).clip(min=1e-8)
            r=a[:,0]@a[:,1].T
            v[loc,0]=((r.argmax(1)==np.arange(n)).astype(float)+(r.argmax(0)==np.arange(n)))/2
            v[loc,1]=1/n
            v[loc,2]=r.diagonal()
            v[loc,3]=1
        q=boot(v,splits['new'])
        r=q[:,:3]/q[:,3:]
        results[key]=dict(n=int(v[:,3].sum()),scores=ci(r),adv=ci(r[:,0:1]-r[:,1:2]))
    save80(f'matched{f}.json',dict(margins=margin,siblings=same,nSibling=int(kept[:,0].sum()),alias=results))
    print('V',np.round(np.array(margin['all']['V']['gain'])[:,:,0],4))
    print('sibling',kept[:,0].sum(),np.round(np.array(same)[:,7],5))
    print('alias',[(k,round(v['scores'][0][0],3),round(v['scores'][1][0],3))for k,v in results.items()])
if __name__=='__main__':relative(int(sys.argv[-1]))
