"""Local B26 validation. Separate normalization over the complete prefix and the mass on the name."""
from p4580_trace import *
def route(f):
    dv=pair(take('V',f))
    delta=np.zeros((2320,11,8,128),'f4')
    delta[mask]=dv
    idx=np.where(mask,length[:,None]-1,-1)
    o=rowtable('model.layers.26.self_attn.o_proj.weight',None).astype('f4').reshape(5120,40,128).transpose(1,2,0)
    gram=o@o.transpose(0,2,1)
    a=take('alpha',f)[:,::-1]*mask[:,None,None,None,:]
    q=take('Q',f)[:,::-1]
    k=np.zeros((2320,11,2,8,128),'f4')
    k[mask]=take('K',f)[:,::-1]
    mag=take('mag',f)[:,:,3].astype('f8')
    num=np.zeros((2,40,7,4));errs=[];diff=[]
    mass=a.sum(-1)
    need((mass<1.00001).all(),'mass')
    # Separately compare predicted log odds within the name from native Q,K (non-name logits cancel).
    for h in range(40):
        g=h//5
        logits=np.einsum('rdjq,rtdq->rdjt',q[:,:,h],k[:,:,:,g])/np.sqrt(128.)
        logits=np.where(mask[:,None,None],logits,-np.inf)
        p=np.exp(logits-logits.max(-1,keepdims=True))
        p/=p.sum(-1,keepdims=True)
        w=a[:,:,h]
        diff.append(np.max(abs(w-p*mass[:,:,h,:,None])))
        d=delta[:,:,g]
        full=np.einsum('rdjt,rtu->rdju',w,d)
        end=w[np.arange(2320),:,:,length-1][...,None]*d[np.arange(2320),length-1][:,None,None]
        proj=full@gram[h]
        power=(full*proj).sum(-1)
        num[:,h,:,0]=power.sum(0)
        num[:,h,:,1]=(end*proj).sum((0,3))
        num[:,h,:,2]=w.sum((0,3))
        num[:,h,:,3]=w[np.arange(2320),:,:,length-1].sum(0)
        errs.append([((np.sqrt(power.clip(min=0))-np.sqrt(mag[:,:,h].clip(min=0)))**2).sum(),mag[:,:,h].sum()])
    res=num.sum((1,2))
    err=np.array(errs).sum(0)
    need(max(diff)<1e-4 and err[0]/err[1]<.02,'reconstruction')
    save80(f'route{f}.json',dict(local=num.tolist(),probabilityError=float(max(diff)),relativeNormSSE=float(err[0]/err[1]),endProj=(res[:,1]/res[:,0]).tolist(),endMass=(res[:,3]/res[:,2]).tolist()))
    print(f,max(diff),err[0]/err[1],res[:,1]/res[:,0],res[:,3]/res[:,2])
if __name__=='__main__':route(int(sys.argv[-1]))
