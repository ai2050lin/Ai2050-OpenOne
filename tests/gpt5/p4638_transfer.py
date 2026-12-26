"""Exploratory decomposition of cross-name transfer after update. No use in fitting."""
from p4638_dynamic import *
def main():
    check_write(L,1<<28)
    d=valid('update1');s0=valid('reload1')
    doc=read(L/'design.json');pp,ids,order=rows38(doc);rr=doc['rows']
    A,B=sources(I),sources(L)
    packs=np.load(d/'adapters.npz')
    x=packs['X'].astype(float);u=packs['U'].astype(float)
    g=np.stack([src[i][1] for a,b,e in pp for i in [a,a+1,b,b+1]for src in (A,B)]).reshape(42,8,10,22,1024)
    truth=np.load(s0/'scores.npy')[:,:5,[0,4,1,5,2,6,3,7],:11].astype(float)
    y=contrastW(truth)
    label=np.array([rr[a]['gold'] for a,b,e in pp])
    mask=np.array([o['ok'] for o in read(L/'guard.json')['cases']])
    delta=(x@x.transpose(0,2,1))[:,None]@u
    move=np.einsum('nbqpd,nsbpd->nsbq',g,delta.reshape(42,4,8,22,-1),optimize=True)
    pred=y[:,:1]+move;actual=y[:,1:]
    np.savez(L/'tangent.npz',linear=pred,actual=actual)
    def margins(z):
        full=np.insert(z,9,0.,axis=-1)
        return full[:,:,:,1]-full[np.arange(42),:,:,label]
    m0=margins(y[:,:1]);lin=margins(pred)-m0;real=margins(actual)-m0
    def stats(m):
        rec={}
        if not sum(m):return rec
        for i,k in enumerate(read(d/'info.json')['arms']):
            out={}
            for j,role in enumerate(['targetSci','targetAlias','otherSci','otherAlias']):
                r=slice(j*2,2*j+2)
                med=lambda v:float(np.median(v[m,i,r].mean(1)))
                out[role]=dict(linear=med(lin),actual=med(real),nonlinear=med(real-lin),rms=float(np.mean((pred[m,i,r]-actual[m,i,r])**2)**.5))
            rec[k]=out
        return rec
    v=np.load(d/'path.npz')['pred'][:42]
    err=lambda z:[float(np.mean((z[:,j:j+2]-actual[:,0,j:j+2])**2)**.5)for j in [0,2,4,6]]
    out=dict(all=stats(np.ones(42,bool)),qualified=stats(mask),startRms=err(pred[:,0]),midRms=err(v),maxStaticLeak=float(abs(move[:,2,4:]).max()))
    write(L/'transfer.json',out);print(out['startRms'],out['midRms'])
if __name__=='__main__':main()
