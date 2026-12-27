"""Single input only. Compute a recurrence over exact embedding matches and rare runs."""
from p4684_panel import *
from safetensors import safe_open
from collections import Counter
import hashlib,torch
torch.set_num_threads(4)
def extract(ids,lookup,common):
    # Only input embeddings and training document frequency. No punctuation or part vocabulary.
    x=np.stack([lookup[k] for k in ids])
    repeated=(x@x.T)>.99999
    np.fill_diagonal(repeated,False)
    last,first=np.where(np.tril(repeated,-5)&(repeated.sum(1)[:,None]==1))
    anchor=int(first[-1]) if len(first) else -1
    stop=int(last[-1]) if len(last) else len(ids)
    spans=[]
    for i,k in enumerate(ids[:stop]):
        if k not in common:
            if not spans or spans[-1][-1]+1!=i:spans.append([])
            spans[-1].append(i)
    spans=spans[:2]
    loc=[-1,-1]
    chunks=[np.zeros_like(x[0]),np.zeros_like(x[0])]
    for i,positions in enumerate(spans):
        loc[i]=positions[0]
        chunks[i]=x[positions].mean(0)
    chosen=next((i for i,p in enumerate(loc) if p>anchor and p>=0),0)
    flipped=int(hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).digest()[0]%2)
    mean=x.mean(0)
    context=x[anchor] if anchor>=0 else mean
    return np.stack([mean,context,*chunks,chunks[chosen],chunks[1-chosen],chunks[chosen^flipped],chunks[1-(chosen^flipped)]]),[anchor,stop,*loc,chosen]
def predict(tag):
    check_write(B,1<<29)
    old.verify(B/'forecast_lock.json')
    root=B/(tag[0]+'t')
    assert sha(root/'arms.npz')==read(root/'done.json')['arms.npz']
    folder=Q if tag=='qwen' else G
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    def tokens(path):
        return [tokenizer.encode(r['text']).ids for r in read(path)]
    train=tokens(previous/f'{tag}_test.json')
    test=tokens(B/f'{tag}.json')
    n=len(train)
    weights='model.embed_tokens.weight'
    shard=read(folder/'model.safetensors.index.json')['weight_map'][weights]
    ids=sorted(set(k for row in train+test for k in row))
    with safe_open(folder/shard,framework='pt',device='cpu') as f:
        vect=torch.nn.functional.normalize(f.get_tensor(weights)[ids].float(),dim=1)
    lookup=dict(zip(ids,vect.numpy()))
    counts=Counter(k for row in train for k in set(row))
    common={k for k,v in counts.items() if v>=.25*n}
    def features(rows):
        return [extract(i,lookup,common) for i in rows]
    observations=features(train+test)
    assert all(np.array_equal(a[0],b[0]) and a[1]==b[1] for a,b in zip(observations[n:],features(test[::-1])[::-1]))
    x=torch.from_numpy(np.stack([a[0]for a in observations]))
    x=torch.nn.functional.normalize(x-x[:n].mean(0),dim=-1)
    dot=x.transpose(0,1)@x[:n].permute(1,2,0)
    d=np.load(root/'arms.npz')
    names=[f'{j:04b}'for j in range(16)]
    target=torch.tensor(np.column_stack([d[k]for k in names]),dtype=torch.float64)
    mu=target.mean(0)
    pred={'constant':mu.repeat(len(test),1).numpy()}
    for key,channels in dict(match=[0,1,4,5],order=[0,1,2,3],shuffle=[0,1,6,7],mean=[0]).items():
        sim=dot[channels].mean(0).double()
        kernel=(sim+sim.square())/2
        w=torch.linalg.solve(kernel[:n]+.1*torch.eye(n),target-mu)
        pred[key]=(mu+kernel[n:]@w).numpy()
    path=B/f'{tag}_pred.npz'
    assert not path.exists()
    np.savez(path,**pred,locations=np.array([a[1] for a in observations[n:]]))
    write(path.with_suffix('.json'),dict(digest=sha(path),time=time.strftime('%F %T'),labels=names,
         development=sha(root/'done.json'),common=sorted(common),reorder=True,code=sha(Path(__file__))))
    print(tag,'prediction sealed',time.strftime('%T'),len(test),flush=True)
if __name__=='__main__':predict(sys.argv[1])
