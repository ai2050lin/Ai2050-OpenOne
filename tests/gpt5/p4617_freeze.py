from p4616_stats import *
import time
J=P/'p4617'
def targets(k,src,dst):
    u=k[:,src][:,:,src].mean((1,2))**.5
    rad=np.sqrt(np.diagonal(k,axis1=1,axis2=2)[:,dst])
    ip=k[:,src][:,:,dst].mean(1)
    cos=ip/(rad*u[:,None]);assert np.max(abs(cos))<1.00001
    return np.stack([np.log(rad),cos,np.broadcast_to(np.log(u[:,None]),rad.shape),ip],-1)
def fit(K,x,d,fold,mask=None):
    result=np.zeros((len(fold),)+d.shape[1:])
    for j in range(4):
        ix=fold!=j;te=~ix
        if mask is not None:ix=ix&mask
        assert not (ix&te).any()
        y=d[ix].reshape(ix.sum(),-1)
        mu=y.mean(0)
        out=mu+x[te][:,ix]@np.linalg.solve(K[ix][:,ix]+.1*np.eye(ix.sum()),y-mu)
        result[te]=out.reshape(result[te].shape)
    return result
def features():
    data=np.load(Z/'pred.npz')
    f=data['features'].astype(float).reshape(101,4,3,-1)[:,[0,2,1,3]].reshape(404,3,-1)
    f/=np.linalg.norm(f,axis=-1,keepdims=True)
    r=read(J/'rows.json')
    keys=[q['ids'][q['start']:q['end']] for q in r if q['q']==4]
    for i,seq in enumerate(keys):
        assert seq==orig['pairs'][i//4]['ab'][i%2]['token'][(i%4)//2]
    vocab=sorted(set(sum(keys,[])))
    x=np.array([[z.count(a)for a in vocab] for z in keys],float)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    l=np.array(list(map(len,keys)))
    length=np.exp(-np.subtract.outer(l,l)**2/4)
    lex=x@x.T;emb=sum(h@h.T for h in f.transpose(1,0,2))/3
    return [np.zeros_like(emb),length,(length+lex)/2,emb,(length+lex+emb)/3]
def freeze():
    check_write(J,1<<27);assert not (J/'lock.json').exists()
    for k,h in read(J/'seal.json').items():assert sha(ROOT/k)==h
    k=np.load(Z/'capture1/kernel.npy')
    y=sum(targets(k,[0,1],list(range(a,a+4)))for a in [2,6])/2
    old=np.load(Z/'late1/scores.npy').astype(float)
    v=center(old-old[:1]).reshape(16,len(test),2,4,11).mean(2).transpose(1,2,0,3)
    kernels=features();pred=[];joint=[]
    for kernel in kernels:
        km=kernel.reshape(101,4,101,4)
        teacher=km[:,:2,:,:2].mean((1,3))
        rr=[];pp=[]
        for b in (0,2):
            ix=np.arange(404).reshape(101,4)[:,b:b+2].ravel()
            rec=kernel[ix][:,ix];u=teacher.repeat(2,0).repeat(2,1)
            h=(rec+u+rec*u)/3
            fold=(families%4).repeat(2)
            rr.append(fit(h,h,y[:,b:b+2].reshape(-1,4),fold).reshape(101,2,4))
            labels=np.zeros((101,2,16,11))
            labels[test]=v[:,b:b+2]
            pp.append(fit(rec,rec,labels.reshape(-1,16,11),fold,(families>=12).repeat(2)).reshape(101,2,16,11))
        pred.append(np.concatenate(rr,1));joint.append(np.concatenate(pp,1))
    np.savez(J/'predictions.npz',terms=pred,routes=joint,fold=families%4,methods=['mean','length','lex','embedding','joint'])
    write(J/'lock.json',dict(time=time.strftime('%F %T'),files={p.relative_to(ROOT).as_posix():sha(p) for p in [J/'seal.json',J/'predictions.npz',J/'protocol.md',J/'rows.json',Path(__file__),Z/'parts.json']}))
    print('locked',np.shape(pred),np.shape(joint))
if __name__=='__main__':freeze()
