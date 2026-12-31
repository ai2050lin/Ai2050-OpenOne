"""Post-hoc CPU check of final RMS readout numerator using native z, with no fitted model."""
from p4766_score import *
from safetensors import safe_open
import torch
def readout():
    folder=MODELS['llama'];params=read(folder/'model.safetensors.index.json')['weight_map']
    def pull(k,ix):
        with safe_open(folder/params[k],framework='pt',device='cpu')as f:
            return f.get_tensor(k)[ix].float().numpy()
    m=read(R/'llama.json');ids=m['target']['31'];gamma=pull('model.norm.weight',slice(None))
    w=pull('model.layers.31.mlp.down_proj.weight',(slice(None),ids))
    cases=np.arange(448,1600,16)
    words=np.r_[m['ref']][cases].tolist()+[2678]
    vocab=pull('lm_head.weight',words+[220,16])
    coeff=(vocab*gamma)@w
    f=np.load(R/'llama/held_old.npz')
    ix=np.r_[cases-448,1152]
    z=f['raw31'][ix,0,:];margin=f['copy'][ix]-f['space'][ix]
    flipped=(margin[:,0]>0)!=(margin[:,38]>0)
    S=read(R/'llama/selection.json')['groups']['format']
    assert all(i>=2 for i in S)
    cols=np.array(S)-2
    delta=z*(coeff[:-2]-coeff[-2])
    assert np.all(z-f['applied31'][ix,38,:]==z*np.isin(np.arange(len(ids)),cols))
    out={}
    for j in cols:
        k=f'B31/U{ids[j]}'
        out[k]=dict(space=float(coeff[-2,j]),one=float(coeff[-1,j]),negativeZ=int((z[:-1,j]<0).sum()),
             wordCoeff=estimate(coeff[:-3,j]),z=estimate(z[:-1,j]),toSpace=estimate(z[:-1,j]*coeff[-2,j]),toWord=estimate(z[:-1,j]*coeff[:-3,j]),
             wordOverSpace=estimate(delta[:-1,j]),example3918=dict(z=float(z[-1,j]),word=float(coeff[-3,j]),delta=float(delta[-1,j])))
    out['joint']=dict(n=72,flip=int(flipped[:-1].sum()),supportsWord=int((delta[:-1,cols].sum(1)>0).sum()),
       delta=estimate(delta[:-1,cols].sum(1)),example3918=float(delta[-1,cols].sum()),raw='Before division by positive RMS. Not a normalized logit change.')
    write(R/'readout.json',out)
    for k,v in out.items():print(k,' '.join(str(v.get(j))[:14]for j in ['space','negativeZ','z','toSpace','toWord','wordOverSpace','example3918']))
    print(out['joint'])
if __name__=='__main__':readout()
