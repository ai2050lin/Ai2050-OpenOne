"""Exploratory ambiguity check. Only new questions; old comparisons remain untouched."""
from p4685_panel import *
from p4685_predict import features,targets,Counter,safe_open,torch
def build(tag):
    tokenizer=Tokenizer.from_file(str((Q if tag=='qwen' else G)/'tokenizer.json'))
    doc=read(B/f'{tag}_test.json')
    rows=[]
    for variant,sub in enumerate(['hidden before','revealed by']):
        for j,r in enumerate(doc):
            if r['query']!=2 or r['role']!=1:continue
            txt=r['text'].replace('visible after cutting it?',sub+' cutting it?')
            ids=tokenizer.encode(txt).ids
            assert ids[:r['end']]==r['ids'][:r['end']] and len(ids)==len(r['ids']) and ids!=r['ids']
            if not variant:assert sum(i!=k for i,k in zip(ids,doc[j^1]['ids']))==1
            rows.append(dict(r,text=txt,ids=ids,variant=variant,parent=j))
    assert len(rows)==768
    for i,r in enumerate(rows):
        if not r['real']:assert rows[i^1]['parent']==(r['parent']^2)
    write(B/f'{tag}_extra.json',rows)
def predict(tag):
    # Fixed predictor trained on identical 768 development rows, including original no-gap controls.
    old.verify(B/'extra_lock.json')
    old.verify(B/'forecast_lock.json')
    folder=Q if tag=='qwen'else G
    root=B/(tag[0]+'t')
    assert sha(root/'arms.npz')==read(root/'done.json')['arms.npz']
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    dev=read(B/f'{tag}_dev.json')
    cases=read(B/f'{tag}_test.json')+read(B/f'{tag}_extra.json')
    data=[(tokenizer.encode(r['text']).ids,len(tokenizer.encode(r['text'].rsplit('\n',1)[0]).ids),r['gap'])for r in dev+cases]
    n=len(dev)
    ids=sorted({k for x,_,_ in data for k in x})
    weights='model.embed_tokens.weight'
    shard=read(folder/'model.safetensors.index.json')['weight_map'][weights]
    with safe_open(folder/shard,framework='pt',device='cpu')as f:
        v=torch.nn.functional.normalize(f.get_tensor(weights)[ids].float(),dim=1)
    lookup=dict(zip(ids,v.numpy()))
    common=set(read(B/f'{tag}_pred.json')['common'])
    x=torch.from_numpy(np.stack([features(i,lookup,common)[0]for i in data]))
    x=torch.nn.functional.normalize(x-x[:n].mean(0),dim=-1)
    dot=x.transpose(0,1)@x[:n].permute(1,2,0)
    pos=torch.tensor([g/8-1 for _,_,g in data])
    Y=torch.tensor(targets(dev,np.load(root/'arms.npz')),dtype=torch.float64)
    mu=Y.mean(0)
    sim=.9*dot[[0,1,4,5,6,7]].mean(0).double()+.1*pos[:,None]*pos[None,:n]
    kernel=(sim+sim.square())/2
    w=torch.linalg.solve(kernel[:n]+.1*torch.eye(n),Y-mu)
    y=(mu+kernel[n:]@w).numpy()
    err=float(abs(y[:2304]-np.load(B/f'{tag}_pred.npz')['match']).max())
    assert err<.0001,err
    f=B/f'{tag}_extrapred.npy'
    assert not f.exists() and not (B/(tag[0]+'c')).exists()
    np.save(f,y[2304:])
    write(f.with_suffix('.json'),dict(time=time.strftime('%F %T'),digest=sha(f),replay=err))
    print(tag,err,flush=True)
def run():
    from p4685_route import runner,s,t,Map
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'extra_lock.json')
    @t.no_grad()
    def go():
        assert sha(B/f'{s.tag}_extrapred.npy')==read(B/f'{s.tag}_extrapred.json')['digest']
        rows=read(B/f'{s.tag}_extra.json')
        x=Map(rows)
        x.donor=x.j^t.as_tensor([0 if r['real']else 1 for r in rows],device='cuda')
        x.execute(True)
    runner.start(go)
if __name__=='__main__':
    if sys.argv[1]=='build':
        assert not (B/'extra_lock.json').exists()
        for tag in models:build(tag)
    elif sys.argv[1]=='predict':predict(sys.argv[2])
    else:run()
