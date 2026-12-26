"""Predict the sign and magnitude of a measured group correction with alternate readers."""
from p4669_eval import *
from safetensors import safe_open
import torch
torch.set_num_threads(4)

def estimate(y,pred,groups):
    num=((y-pred)**2).reshape(len(y),-1).sum(1)
    den=(y**2).reshape(len(y),-1).sum(1)
    families=np.unique(groups)
    stats=np.array([[num[groups==f].sum(),den[groups==f].sum()]for f in families])
    samples=np.random.default_rng(4669).multinomial(len(stats),[1/len(stats)]*len(stats),10000)@stats
    return dict(gain=float(1-num.sum()/den.sum()),interval=np.quantile(1-samples[:,0]/samples[:,1],[.025,.975]).tolist(),
                sign=float((y*pred>0).mean()),cos=cosine(pred,y),rms=rms(y))
def predict(tag):
    path=verify(tag)
    folder=Q if tag=='qwen'else G
    weightmap=read(folder/'model.safetensors.index.json')['weight_map']
    state=np.load(path/'scores.npz')
    ids=list(state['names'])
    report={}
    for k in layers:
        activations=np.load(path/f'group{k}.npz')
        cols=activations['ids'][:5].ravel()
        key=f'model.layers.{k}.mlp.down_proj.weight'
        with safe_open(folder/weightmap[key],framework='pt',device='cpu')as f:
            weight=f.get_tensor(key)[:,cols].float()
        z=torch.from_numpy(activations['products'][:,:320]).view(n,2,2,2,320)
        w=((z[:,1]-z[:,1].flip(2))*.5@weight.T).numpy()
        observed=state['b'+str(k)]
        diff=(observed[ids.index('joint')]-observed[ids.index('mid')]).reshape(n,2,2,2,-1)
        red=(diff[:,1,:,:,8]-diff[:,1,:,:,4]).astype(float)
        g=np.load(path/f'gradient{k}.npy').reshape(n,2,2,2,-1)
        train=g[plant].astype(float)
        train_mean=train.mean(0)
        report[k]={}
        for key in ['plant2','latin2','common2','food0','plant4','season4']:
            mask=masks[key]
            target=red[mask]
            reader=g[mask,1]
            source=np.broadcast_to(train_mean,(len(reader),*train_mean.shape)).copy()
            if key=='plant2':
                for fam in np.unique(family[plant]):
                    keep=family[plant]!=fam
                    source[~keep]=train[keep].mean(0)
            null=next(i for i,v in enumerate(tasks) if v['family']=='null' and v['role']==int(key[-1])
                      and (v['kind']=='season')==(key=='season4'))
            refs={'self':reader,'opposite':reader[:,:,::-1],'pair':reader.mean(2,keepdims=True),
                  'otherB':source[:,1],'otherA':source[:,0],
                  'commonA':source[:,0].mean((1,2),keepdims=True),
                  'unknown':g[null,1]}
            report[k][key]={}
            for label,direction in refs.items():
                pred=(w[mask]*direction).sum(-1)
                report[k][key][label]=estimate(target,pred,family[mask])
    write(B/(tag+'_prediction.json'),report)
if __name__=='__main__':
    check_write(B,1<<26)
    for tag in sys.argv[1:]:predict(tag)
