"""Train only on the 16 development groups. No test endpoints or manually annotated spans."""
from p4685_panel import *
from safetensors import safe_open
from collections import Counter
import torch
torch.set_num_threads(4)
def features(seq,lookup,common):
    ids,end,gap=seq
    x=np.stack([lookup[i] for i in ids])
    spans=[]
    for j,k in enumerate(ids[:end]):
        if k not in common:
            if not spans or spans[-1][-1]+1!=j:spans.append([])
            spans[-1].append(j)
    spans=spans[:2]
    tail=x[end:]
    c=[x[g].mean(0) for g in spans]
    anchors=[x[max(0,g[0]-2)] for g in spans]
    while len(c)<2:
        c.append(np.zeros_like(x[0]))
        anchors.append(c[-1])
    strength=(np.stack(anchors)@tail.T).max(1)
    p=1/(1+np.exp(-12*(strength[0]-strength[1])))
    return np.stack([x.mean(0),tail.mean(0),*c,p*c[0]+(1-p)*c[1],p*c[1]+(1-p)*c[0],anchors[0],anchors[1]]),p
def targets(doc,arms):
    ix=np.arange(len(doc))
    goal=[r['goal']for r in doc]
    def margin(key):
        v=arms[key].astype(float)
        a=v[ix,goal].copy()
        v[ix,goal]=-np.inf
        return a-v.max(1)
    return np.column_stack([*(margin('111')-margin(k)for k in ['011','101','110']),arms['111'],arms['000']])
def predict(tag):
    check_write(B,1<<29)
    old.verify(B/'forecast_lock.json')
    old.verify(B/'seal.json')
    root=B/(tag[0]+'t')
    assert sha(root/'arms.npz')==read(root/'done.json')['arms.npz']
    folder=Q if tag=='qwen' else G
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    def single(text,gap):
        return tokenizer.encode(text).ids,len(tokenizer.encode(text.rsplit('\n',1)[0]).ids),gap
    dev=read(B/f'{tag}_dev.json')
    train=[single(r['text'],r['gap']) for r in dev]
    test=[single(r['text'],r['gap'])for r in read(B/f'{tag}_test.json')]
    n=len(train)
    weights='model.embed_tokens.weight'
    shard=read(folder/'model.safetensors.index.json')['weight_map'][weights]
    ids=sorted(set(k for row,end,gap in train+test for k in row))
    with safe_open(folder/shard,framework='pt',device='cpu') as f:
        vect=torch.nn.functional.normalize(f.get_tensor(weights)[ids].float(),dim=1)
    lookup=dict(zip(ids,vect.numpy()))
    counts=Counter(k for row,_,_ in train for k in set(row))
    common={k for k,v in counts.items() if v>=.25*n}
    obs=[features(i,lookup,common) for i in train+test]
    assert all(np.array_equal(a[0],features(row,lookup,common)[0])for a,row in zip(obs[n:][::-1],test[::-1]))
    x=torch.from_numpy(np.stack([a[0]for a in obs]))
    x=torch.nn.functional.normalize(x-x[:n].mean(0),dim=-1)
    dot=x.transpose(0,1)@x[:n].permute(1,2,0)
    pos=torch.tensor([g/8-1 for _,_,g in train+test])
    Y=torch.tensor(targets(dev,np.load(root/'arms.npz')),dtype=torch.float64)
    mu=Y.mean(0)
    center=mu.clone()
    center[:3]=torch.quantile(Y[:,:3],.5,dim=0)
    pred={'constant':center.repeat(len(test),1).numpy()}
    for key,channels in dict(match=[0,1,4,5,6,7],order=[0,1,2,3,6,7],noGap=[0,1,4,5,6,7],mean=[0]).items():
        sim=dot[channels].mean(0).double()
        if key not in ('noGap','mean'):sim=.9*sim+.1*pos[:,None]*pos[None,:n]
        kernel=(sim+sim.square())/2
        w=torch.linalg.solve(kernel[:n]+.1*torch.eye(n),Y-mu)
        pred[key]=(mu+kernel[n:]@w).numpy()
    path=B/f'{tag}_pred.npz'
    assert not path.exists() and not (B/tag[0]).exists()
    np.savez(path,**pred,p=np.array([a[1]for a in obs[n:]]))
    write(path.with_suffix('.json'),dict(digest=sha(path),time=time.strftime('%F %T'),labels=['H','R','Q','111:11','000:11'],
         development=sha(root/'done.json'),common=sorted(common),reorder=True,code=sha(Path(__file__))))
    print(tag,'prediction sealed',time.strftime('%T'),len(test),flush=True)
if __name__=='__main__':predict(sys.argv[1])
