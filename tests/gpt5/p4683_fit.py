"""Train only on P4680. Native material token pools are known at input."""
from p4683_panel import *
from safetensors import safe_open
def tokens(tag,rows):
    path=Q if tag=='qwen' else G
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    def spans(r):
        if 'mat' in r:return r['mat']
        pair=materials(False)[r['group']]
        text=r['text']
        loc=[]
        for role,i in zip(('coating','core'),[r['a'],r['b']]):
            pre='a '+role+' of'
            a=text.index(pre)+len(pre)
            b=a+1+len(pair[i][0])
            assert text[a+1:b]==pair[i][0]
            indices=[]
            for p in [a,b]:
                ids=tok.encode(text[:p]).ids
                assert r['ids'][:len(ids)]==ids
                indices.append(len(ids))
            loc.append(indices)
        return loc
    ids=[[r['ids'][a:b] for a,b in spans(r)] for r in rows]
    vocab=sorted({i for pair in ids for seq in pair for i in seq})
    k='model.embed_tokens.weight'
    name=read(path/'model.safetensors.index.json')['weight_map'][k]
    with safe_open(path/name,framework='pt',device='cpu') as f:
        v=f.get_tensor(k)[vocab].float().numpy()
    look=dict(zip(vocab,v))
    return np.array([[np.mean([look[j] for j in seq],axis=0) for seq in pair] for pair in ids])
def sv(x):
    _,v=np.linalg.eigh(x@x.T)
    w=x.T@v[:,-32:]
    return np.linalg.qr(w)[0].astype('f')
def fit(tag):
    src=dev/tag[0]
    n=1536
    rows=read(dev/f'{tag}_test.json')['rows'][:n]
    data=read(B/f'{tag}.json')
    doc=rows+data['rows'][:data['n']]
    rng=np.random.default_rng(4683)
    h=np.load(src/'last.npy',mmap_mode='r')[28,:n].astype('d')
    d=np.load(U/(tag[0]+'t')/'operations.npz')['direct'].astype('d')
    delta=h[np.arange(n)^1]-h
    r=delta-(delta@d)[:,None]*d/(d@d)
    a,b=r[::4],r[2::4]
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    b=b/np.linalg.norm(b,axis=1,keepdims=True)
    mu=np.stack([a.mean(0),b.mean(0)])
    x=a-mu[0]
    y=b-mu[1]
    raw=sv(a-b)
    basis=sv(x-y)
    sham=sv(x-y[rng.permutation(len(y))])
    z=np.load(src/'arms.npz')
    site=np.load(src/'site.npz')
    ids=site['ids'][0]
    change=np.load(src/'plus_products.npy',mmap_mode='r')[:n]
    scale=np.sqrt((change**2).mean(0))
    # Estimate baseline product RMS from the frozen development activity.
    act=np.load(dev/(tag[0]+'t')/'site.npz')['activity']
    norm=site['norm']
    features=np.log(np.stack([act/norm,norm],1).clip(1e-8))
    features/=features.std(0)
    avail=np.ones(len(norm),bool);avail[ids]=False
    ctrl=[]
    for i in ids:
        cost=((features-features[i])**2).sum(1)
        j=int(np.where(avail,cost,np.inf).argmin())
        ctrl.append(j);avail[j]=False
    sel=np.stack([ids,ctrl])
    target=np.column_stack([*[z[key][:n] for key in ['base','joint','order','plus']],change[:,ids]])
    pos=np.array([[r['inner'],r['order']] for r in doc])
    np.savez(B/f'{tag}_fit.npz',mu=mu.astype('f'),raw=raw,basis=basis,sham=sham,sel=sel,scale=scale[sel],
         target=target,pos=pos,tok=tokens(tag,doc),scramble=rng.permutation(pos[:,0]),match=features[sel],
         norm=norm[sel],d=d.astype('f'))
    print(tag,sel[:,0],len(doc),target.shape)
if __name__=='__main__':
    for tag in models:fit(tag)
