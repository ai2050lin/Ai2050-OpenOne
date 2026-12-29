"""Post-hoc question by pathway contrast, not a preregistered test."""
from p4724_score import *
def run(tag):
    ds,sel=subsets(tag,read(R/f'{tag}.json'))
    y=np.load(R/tag/'test.npy').astype(float)[:,sel['latin']]
    n=y.shape[1];w=weights(n)
    sq=np.stack([(center(y[[1,2,4]][:,:,:,:,q,l:h]-y[:1,:,:,:,q,l:h])**2).sum((2,4)) for q,(l,h)in enumerate(limits)],-1)
    def calc(weights):
        vals=(weights@sq.transpose(1,0,2,3).reshape(n,-1)).reshape(-1,3,2,2)
        delta=((vals[:,1]-vals[:,2])/vals[:,0]).mean(1)
        return np.column_stack((delta,delta[:,0]-delta[:,1]))
    x=calc(np.ones((1,n)))[0]
    out=np.stack([x,*np.quantile(calc(w),[.025,.975],axis=0)],1)
    orig=read(R/tag/'results.json')['recovery']['latin']['cells']
    assert np.allclose(x[:2],(np.array(orig[4])-orig[2]).mean(0))
    write(R/tag/'interaction.json',dict(exploratory=True,up_minus_gate_flower=out[0].tolist(),up_minus_gate_season=out[1].tolist(),interaction=out[2].tolist()))
    print(tag,np.round(100*out,3))
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:run(tag)
