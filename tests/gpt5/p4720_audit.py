"""Independent indexing and recoding in 55 color margins. Extra controls never replace the registered tests."""
from p4720_score import *
from safetensors import safe_open
def labels():
    p=P/'flower_species_colour_v1/congeneric-alias-card/plantlst.txt'
    primary={};syn=collections.defaultdict(set);selected=set(ids)
    for x in csv.DictReader(p.open(encoding='cp1252',errors='replace')):
        i=x['Symbol']
        if i not in selected:continue
        n=' '.join(x['Scientific Name with Author'].split()[:2])
        if not x['Synonym Symbol']:primary[i]=[n,x['Common Name'].lower()]
        else:syn[i].add(n)
    cl=[]
    for z in plants:
        i=z['obj'];a,b=z['names']
        assert a==primary[i][0],(i,a,primary[i])
        assert b.lower()==primary[i][1] or b in syn[i]
        cl.append(b.lower()==primary[i][1])
    return np.array(cl),sha(p)
def checkearly(tag):
    p=verified(tag,'basis')
    doc=read(R/f'{tag}.json');m=np.load(p/'kernels.npz')
    for f,h in read(p/'kernels.json').items():assert sha(p/f)==h
    ts=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for z in doc['rows']+doc['donors']+doc['aux']:assert ts.encode(z['text']).ids==z['ids']
    book=np.array([z['name'] for z in doc['donors'][::2]],dtype=object).reshape(2,D)
    for j in range(2):
        for i in range(D):
            op=doc['donors'][2*(j*D+i)]
            assert op['i']==ids[i]and op['ids'][op['start']:op['start']+len(book[j,i])]==book[j,i]
            assert ts.encode(' '+plants[i]['names'][j],add_special_tokens=False).ids==book[j,i]
    for i,j in zip(u,v):
        assert g[i]==g[j]and gold[i]==gold[j]and plants[i]['family']==plants[j]['family']
        assert all(set(book[0,l]).isdisjoint(book[1,k])for l in(i,j)for k in(i,j))
        assert set(book[1,i]).isdisjoint(book[1,j])
    key='model.embed_tokens.weight';folder=MODELS[tag]
    with safe_open(folder/read(folder/'model.safetensors.index.json')['weight_map'][key],framework='pt',device='cpu')as f:
        E=f.get_slice(key)
        emb={i:E[i:i+1].float()[0].numpy().astype(float) for i in set(sum(book.flatten().tolist(),[]))}
    h=np.stack([[np.mean([emb[i]for i in w],0)for w in row]for row in book])
    h-=h.mean(1,keepdims=True);h/=np.linalg.norm(h,axis=-1,keepdims=True)
    diff=float(np.max(np.abs(h@h.transpose(0,2,1)-m['d0'][0])))
    assert diff<1e-5
    return diff
def raw55(z):
    i,j=np.triu_indices(11,1)
    d=2*np.diff(z.astype(float),axis=-2)[...,0,:]
    return (d[...,i]-d[...,j])/np.sqrt(11)
def audit(tag):
    cl,src=labels();emb=checkearly(tag)
    x=verified(tag,'basis');y=verified(tag,'validate')
    out=read(R/(tag+'_score.json'))
    a=np.load(x/'test.npz');b=np.load(y/'test.npz');f=np.load(R/(tag+'_pred.npz'))
    assert (R/(tag+'_pred.json')).stat().st_mtime_ns<(y/'plan.json').stat().st_mtime_ns
    assert np.array_equal(f['m'],b['dist'])
    for f0,h in read(R/(tag+'_pred.json')).items():
        root=ROOT/'tests/gpt5' if f0=='p4720_predict.py' else R
        assert sha(root/f0)==h
    e={}
    def eq(k,a,b,tol=1.e-6):
        err=float(np.max(np.abs(a-b)));assert err<tol,(k,err);e[k]=err
    eq('budget',(f['m']**2).sum(1),12)
    eq('zero-layer',a['trace'][:11][np.triu_indices(12,1)],0.,.005)
    eq('replay',a['natural'],b['natural'],.005)
    eq('common',a['common'],b['common'],.005)
    h=raw55(a['profile'])-raw55(a['common'])[:,:,None,None]
    target=raw55(b['profile'])-raw55(b['common'])[:,:,None,None]
    pred=np.stack([sum(w[j]*h[:,:,j]for j in range(12))for w in b['dist']],axis=2)
    def rel(h,y):return np.linalg.norm(h-y)/np.linalg.norm(y)
    val=rel(pred[80:],target[80:])
    eq('error55',val,out['stages']['all']['local'][0])
    eq('sum',sum(v[0]for v in out['stages']['layer']['fraction']),1.)
    for i in range(4):
        eq('profile'+str(i),rel(pred[80:,:,i],target[80:,:,i]),out['stages'][str(i)]['local'][0])
    # Refit via primal system with unpenalized intercept using the 55 margins.
    mm=np.load(x/'kernels.npz')
    for k in [0,8,14]:
        gram=mm['r'+str(k)][int(k>0)].astype(float)
        for o in [0,1]:
            K=gram[o]
            G=np.block([[K[:,:80]+.08*np.eye(80),np.ones((80,1))],[np.ones((1,80)),np.zeros((1,1))]])
            z=pred[:80,o].reshape(80,-1)
            fit55=np.column_stack([K[:,80:].T,np.ones(80)])@np.linalg.solve(G,np.vstack([z,np.zeros_like(z[:1])]))
            i,j=np.triu_indices(11,1);q=f['early'+str(k)][:,o]
            eq('early'+str(k)+'-'+str(o),fit55.reshape(*q.shape[:-1],55),(q[...,i]-q[...,j])/np.sqrt(11),.001)
    aa=raw55(b['plant'])-raw55(b['common'][80:92])[:,:,None,None]
    z=relation(aa)
    eq('adv55',group(z[:,:,2],g[u]).mean(),out['alignment']['all']['adv'][0])
    t0=dc_fold(aa,f['fold'])
    for method in ('plant0','plant8','plant14','plantV'):
        s0=dc_fold(f[method],f['fold'])
        s0=(s0[...,i]-s0[...,j])/np.sqrt(11)
        def power(y):return group((y*y).mean((1,2,4)),g).mean()
        eq(method,1-power(t0-s0)/power(t0),out['forecast'][method][0])
    report=dict(embeddingMax=emb,checks=e,primaryNames=int(cl.sum()),acceptedScientificSynonyms=int((~cl).sum()),usda=src,
        commonOnly=summarize(z,cl[u]&cl[v]),unchangedNameForm=int(sum((cl[u]==cl[v]))),
        controls={k:read((x if k=='basis'else y)/'audit.json')for k in ['basis','validate']})
    write(R/(tag+'_audit.json'),report)
    return report
if __name__=='__main__':
    for tag in MODELS:
        if (R/(tag+'_score.json')).exists():print(tag,audit(tag)['checks'])
