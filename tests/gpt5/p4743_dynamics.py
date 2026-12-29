"""Retrospective checks: separate between-domain and within-domain skill and Gate timing."""
from p4743_score import *
def dynamics(tag):
    doc,L,e,out=dataset(tag)
    masks0,_,_=masks(tag,doc,L,out)
    nat=L['free_own'];base=L['free_omit'];a=nat-base
    y=response(a,L['free_alias']-base)
    s=np.load(R/tag/'stages.npz')['scores'].astype(float)
    stage={};pred={};pair={}
    def residual(v):
        v=v.reshape(-1,4,2,2,v.shape[-1])
        return (v-v.mean(1,keepdims=True)).reshape(-1,v.shape[-1])
    def corr(u,v):
        u=u-u.mean(0);v=v-v.mean(0)
        return (u*v).sum(0)/np.maximum(np.sqrt((u**2).sum(0)*(v**2).sum(0)),1e-12)
    for name in ['all','daily','plant','plantGenus','ownGroup']:
        mask=masks0[name]
        if not mask.any():continue
        stage[name]={};pred[name]={}
        for j,h in enumerate(s):
            d=doc['model']['blocks']-5+j
            no,orig,tgt=center(h[0])[:,mask]
            b=tgt-no;g=center(h[1,2]-h[1,0])[mask];z=orig-no
            stage[name][str(d)]=dict(n=int(mask.sum()),gCos=cos(b,g).mean(),gGain=mse(g).mean()/mse(b).mean(),gDiff=mse(g-b).mean(),
                     alignment=cos(z,b).mean(),skill=1-mse(z-b).sum()/mse(z).sum(),
                     winner=int((win(orig)==win(nat[mask])).sum()))
        for key in ['lex','hs0','hs8','hs14']:
            z=e[key]
            p=residual(z)[mask];r=residual(y)[mask]
            skill=1-((p-r)**2).sum(0)/np.maximum((r*r).sum(0),1e-15)
            pred[name][key]=dict(rawCorr=corr(z[mask],y[mask]).tolist(),within=skill.tolist(),withinCorr=corr(p,r).tolist())
        den=mse(a)[mask].mean()
        B={k:mse(L['free_'+k]-nat)[mask]for k in ['alias','omit','half','reverse','third','ind','indrev']}
        C={k:mse(L['g_'+k]-nat)[mask]for k in ['alias','omit','reverse','third','ind','indrev']}
        def basic(err):
            m={k:v.reshape(-1,16).mean(1) for k,v in err.items()}
            strict=(m['alias']<np.minimum.reduce([m['omit'],m['reverse'],m['third'],(m['ind']+m['indrev'])/2]))
            return int(strict.sum())
        pair[name]=dict(freeBetter=basic(B),gBetter=basic(C),groups=int(mask.sum()//16),
                        sameDirection=cos((L['free_alias']-base)[mask],(L['free_reverse']-base)[mask]).mean(),
                        halfMinusLinear=mse((L['free_half']-.5*(L['free_alias']+base))[mask]).mean()/den)
    write(R/f'{tag}_dynamics.json',dict(stages=stage,individual=pred,strict=pair))
    print(tag,pair['all'],pred['all']['hs14'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:dynamics(tag)
