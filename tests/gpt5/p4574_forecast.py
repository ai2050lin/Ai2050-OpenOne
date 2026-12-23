"""Recalibrate P4572, using the original row order and only name inputs."""
from p4574_gpu import *
import re
from tokenizers import Tokenizer
from safetensors import safe_open
GL=ROOT/'tests/glm5/result'
D74=OUT/'forecast'
TRAIN=668
def center(x):return x-x.mean(-1,keepdims=True)
def rowtable(name,ids):
    w=jsonread(b.MODEL/'model.safetensors.index.json')['weight_map']
    with safe_open(str(b.MODEL/w[name]),framework='pt') as f:
        if ids is None:return f.get_tensor(name).float().numpy().astype(float)
        a=f.get_slice(name)
        return {i:a[i:i+1].float().numpy()[0].astype(float) for i in sorted(set(ids))}

def features(spans,tok,emb):
    tri=np.zeros((len(spans),4096));seq=[np.stack([emb[i]for i in s])for s in spans]
    for j,s in enumerate(spans):
        a=re.sub('[^a-z]','',tok.decode(s).lower())
        for i in range(len(a)-2):
            tri[j,int(hashlib.sha256(a[i:i+3].encode()).hexdigest(),16)%4096]=1
    def key(x):
        # Causal prefix mean gates the current token, fixed and no trained lexical IDs.
        y=x.cumsum(0)/np.arange(1,len(x)+1)[:,None]
        return (x*(1+np.tanh(y/np.maximum((y*y).mean(1,keepdims=True)**.5,1e-10)))).sum(0)
    return dict(sum=np.stack([x.sum(0) for x in seq]),last=np.stack([x[-1] for x in seq]),spelling=tri,
        length=np.array([[len(x)] for x in seq],float),ordered=np.stack([key(x) for x in seq]),
        reverse=np.stack([key(x[::-1]) for x in seq]))

def kernel(x,y):
    mu=x.mean(0);sd=x.std(0)+1e-8
    z=(x-mu)/sd
    return z@z.T,((y-mu)/sd)@z.T
def regress(x,Y,g):
    # Dual prediction weights, precompute response Gram matrices for CV.
    alphas=np.array([.01,.1,1,10,100,1000,10000,100000])
    losses=[]
    for f in np.array_split(np.random.default_rng(4572).permutation(np.unique(g)),5):
        it=np.isin(g,f);ii=np.flatnonzero(~it);jj=np.flatnonzero(it)
        if len(jj)<5:continue
        K,c=kernel(x[ii],x[jj])
        lam,V=np.linalg.eigh(K)
        weights=((c@V)[None]/(np.maximum(lam,0)+alphas[:,None,None]))@V.T
        weights+=(1-weights.sum(-1,keepdims=True))/len(ii)
        errs=[]
        for y in Y.values():
            a=y[ii];b0=y[jj]
            if a.shape[1]>200:
                errs.append(((weights@(a@a.T)*weights).sum((1,2))-2*(weights*(b0@a.T)).sum((1,2))+(b0*b0).sum())/b0.size)
            else:errs.append(((weights@a-b0)**2).mean((1,2)))
        losses.append(errs)
    K,c=kernel(x[:TRAIN],x[TRAIN:])
    out={};alpha={}
    for (key,y),err in zip(Y.items(),np.mean(losses,0)):
        a=alphas[err[:5 if key in ('legacy','raw') else 8].argmin()]
        m=y[:TRAIN].mean(0)
        out[key]=np.linalg.solve(K+a*np.eye(len(K)),c.T).T@(y[:TRAIN]-m)+m
        alpha[key]=float(a)
    return out,alpha

def evaluate(pred,y,g,keys):
    # Paired species permutations include fixed points. Test gain against each alternative.
    groups=[np.flatnonzero(g==k) for k in np.unique(g)]
    rng=np.random.default_rng(4574)
    draw=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),4000)
    perm=np.zeros((3999,len(g)),int)
    for j in groups:perm[:,j]=j[rng.random((3999,len(j))).argsort(1)]
    loss={k:np.square(v-y).mean(1).reshape(-1,2) for k,v in pred.items()}
    out=dict(mse={k:float(v.mean())for k,v in loss.items()},compare={})
    for key in keys:
        for k in pred:
            if k==key:continue
            gap=loss[k]-loss[key]
            boot=(draw@np.stack([gap[j].sum(0)for j in groups]))/(draw@np.array([len(j)for j in groups]))[:,None]
            # Constants cancel when permuting responses.
            m=sum((pred[key][h::2]-pred[k][h::2])@y[h::2].T for h in (0,1))
            p=(1+np.count_nonzero(m[np.arange(len(g)),perm].sum(1)>=m.diagonal().sum()-1e-8))/4000
            out['compare'][key+'-'+k]=dict(gain=float(gap.mean()),ci=np.quantile(np.column_stack([boot,boot.mean(1)]),[.025,.975],axis=0).T.tolist(),p=float(p))
    return out
def routine():
    check_write(OUT,500*2**20);D74.mkdir(exist_ok=True)
    pl=jsonread(OUT/'neuron1/offline_plan.json')
    sources=[GL/'p4571/main/field.npz',GL/'p4572/main/field.npz',GL/'p4572/main/run.json',GL/'p4572/plan/cases_meta.npy',GL/'p4572/smoke/field.npz',P/'p4534/pairs/local/panel.npz']+[U/f'clock2/local/steps{i}.npy'for i in range(8)]
    save(D74/'protocol.json',dict(code=sha(Path(__file__)),design=pl['design']['forecast'],alpha='old grid for raw/legacy only, extended up to 1e5 otherwise. Exploratory recurrent ridge fixed alpha 5120; signed sources separate from causality.',inputs={str(f.relative_to(ROOT)):sha(f)for f in sources}))
    sub,rows=b.inputs()
    choices=pl['choices'];c34=jsonread(P/'p4534/pairs/offline_plan.json')['design']
    need(c34['choices']==choices,'colors')
    test=jsonread(sources[2])['cases']
    cases=[json.loads(v)for v in np.load(sources[3],allow_pickle=True)]
    panel=np.load(sources[5])
    need(len(test)==len(cases)==284 and all(all(v[k]==x for k,x in c.items()) and c['form']==j%2 and c['gold']==panel['gold'][c['subject']] for j,(v,c) in enumerate(zip(cases,test))),'gold')
    need(not {v['code']for v in test}&{v['code']for v in sub},'subject overlap')
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    spans=[r['ids'][18:r['pos'][5]+1] for r in rows[::2]]+[c['ids'][c['name0']:c['name1']+1]for c in cases]
    need(all(tok.decode(s)==c['name_text']for s,c in zip(spans[TRAIN:],cases)),'decode')
    E=rowtable('model.embed_tokens.weight',sum(spans+choices,[]))
    W=rowtable('lm_head.weight',sum(choices,[]));norm=rowtable('model.norm.weight',None)
    eps=jsonread(b.MODEL/'config.json')['rms_norm_eps']
    features0=features(spans,tok,E)
    x=features0['sum']
    fb,ft=map(np.load,sources[:2])
    def pool(a):return a.reshape(668,2,-1).mean(1)
    def join(a,b0):return np.vstack([pool(a),b0.reshape(284,-1)]).astype(float)
    H=join(fb['name_hs8_A'],ft['name_hs8'])
    D=H-x
    S=join(fb['score'][:,0],ft['score'])
    def lens(h,w):
        if w is W:h=h*norm/np.sqrt((h*h).mean(1,keepdims=True)+eps)
        return np.stack([np.logaddexp.reduce(h@np.stack([w[t]for t in ids]).T,1)for ids in choices],1)
    Y=dict(raw=S,legacy=join(lens(fb['name_hs8_A'],E),lens(ft['name_hs8'].reshape(284,-1),E)),behavior=center(S),increment=D,
        perToken=D/features0['length'],proxy=center(lens(D,E)),head=center(lens(H,W)-lens(x,W)))
    gt=np.array([v['genus'] for v in test]);gb=np.repeat([s['genus']for s in sub],2)
    gold=np.array([c['gold']for c in test]);hit=S[TRAIN:].argmax(1)==gold
    smoke=np.load(sources[4])['score']
    need(np.array_equal(smoke.reshape(16,11),S[TRAIN:TRAIN+16]),'smoke replay')
    report=dict(colors=c34['colors'],correct=int(hit.sum()),hits=hit.reshape(-1,2).sum(0).tolist(),both=int(hit.reshape(-1,2).all(1).sum()),smoke=int(hit[:16].sum()),genera=len(set(gt)),alphas={})
    pred={k:dict(mean=np.broadcast_to(v[:TRAIN].mean(0),v[TRAIN:].shape),genus=np.stack([v[:TRAIN][gb==g].mean(0)for g in gt]))for k,v in Y.items()}
    for name,feat in features0.items():
        print(clock(),name,flush=True)
        yp,al=regress(feat,Y,gb)
        report['alphas'][name]=al
        for k in Y:pred[k][name]=yp[k]
    # Free-running state model vs frozen input at every block. No held-out H in the recurrence.
    state=x[:TRAIN];run=x[TRAIN:].copy();frozen=run.copy()
    for i in range(8):
        target=pool(np.load(sources[6+i],mmap_mode='r')[:,1,0]).astype(float)
        if i==7:
            replay=np.load(U/'clock2/local/arms.npy',mmap_mode='r')[:,0]
            need(np.array_equal(pool(replay),target),'P4569 alignment')
            report['P4569vs71']=float(np.linalg.norm(target-H[:TRAIN])/np.linalg.norm(H[:TRAIN]))
            # Both recurrent and fixed fit P4569 only. P4571 has a different batch implementation.
        shift=target-state
        for base,cur,dest in [(state,run,run),(x[:TRAIN],x[TRAIN:],frozen)]:
            K,c=kernel(base,cur)
            dest+=np.linalg.solve(K+5120*np.eye(TRAIN),c.T).T@(shift-shift.mean(0))+shift.mean(0)
        state=target
    for key,h in [('recur',run),('fixed',frozen)]:
        pred['increment'][key]=h-x[TRAIN:]
        pred['proxy'][key]=center(lens(h-x[TRAIN:],E))
        pred['head'][key]=center(lens(h,W)-lens(x[TRAIN:],W))
    for k,v in Y.items():
        report[k]=evaluate(pred[k],v[TRAIN:],gt[::2],['sum','ordered']+(['recur']if 'recur'in pred[k]else []))
    for k,ref in [('legacy',10.437574),('raw',1.352373)]:need(abs(report[k]['mse']['sum']-ref)<.0001,(k,report[k]['mse']))
    report['legacyOnlyE']=float(((lens(x[TRAIN:],E)-Y['legacy'][TRAIN:])**2).mean())
    report['energyEoverH']=float(np.sum(x[TRAIN:]**2)/np.sum(H[TRAIN:]**2))
    report['centeredHit']={k:int((v.argmax(1)==gold).sum())for k,v in pred['behavior'].items()}
    save(D74/'report.json',report)
    np.savez(D74/'predictions.npz',**{k+'_'+n:h for k,v in pred.items()for n,h in dict(v,truth=Y[k][TRAIN:]).items()})
    for k in Y:print(k,report[k]['mse'])
if __name__=='__main__':routine()
