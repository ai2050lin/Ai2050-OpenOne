"""Does the gradient predict individual departures from a shared template? Leave one whole pair out."""
from p4585_effects import *
def inspect85():
    sc=np.load(R85/'combined/scores.npz');fc=np.load(R85/'grad2/local/forecast.npz')
    out={}
    for arm in ARMS+['guard']:
        src=sc if arm!='guard' else np.load(R85/'step2/local/scores.npz')
        pred=relative(fc[arm] if arm!='guard'else np.load(R85/'step2/local/projected.npz')['pred'])
        up=relative(margin(src[arm][:,:,0])-margin(src['base'])[:,None])
        d=out[arm]={}
        for j,k in enumerate(['novel','trueMinusWrong','sameMinusNeighbor','aliasRewriteGap']):
            def take(y):
                if not j:return y[:,:,1:]
                i=[0,3,0,4][j]
                return (y[:,:,i]-y[:,:,i+6])[:,:,None]
            y=take(up);p=take(pred)
            def loo(z):return (z.sum((0,1))-z.sum(1,keepdims=True))/((len(z)-1)*2)
            def err(v):return np.sum((v-y)**2,axis=(1,2),dtype=np.float64)
            mse,base,zero,cal=err(p),err(loo(y)),err(0),err(p+loo(y-p))
            if base.sum()<1e-10:continue
            boot=np.random.default_rng(4585).multinomial(len(y),np.full(len(y),1/len(y)),5000)
            d[k]=dict(R0=float(1-mse.sum()/zero.sum()),Rmean=float(1-mse.sum()/base.sum()),
                RbiasCorrected=float(1-cal.sum()/base.sum()),ci=np.quantile(1-(boot@mse)/(boot@base).clip(min=1e-12),[.025,.975]).tolist(),
                medianMAE=float(np.median(np.abs(p-y))),mae=float(np.abs(p-y).mean()),count=int(np.sum(np.abs(y)>1.e-5)))
        print(arm,[round(v['Rmean'],4)for v in d.values()])
    save(R85/'departure.json',out)
if __name__=='__main__':inspect85()
