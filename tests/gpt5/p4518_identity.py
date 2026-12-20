"""Retrospective name matching at fixed landmarks. Queries see both candidates; not an editor."""
from p4518_neighbors import *
I18=BASE18/'identity'
LAND=[0,5,12,20,27,31,34]
def identity18(q,log):
    from safetensors import safe_open
    from scipy.sparse import csr_matrix
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    ij,meta=pairs18(q,m,z,f,b,te);i,j=ij.T
    files=np.load(N18/'local'/'panel.npz')
    need(np.array_equal(ij,files['ij']),'pairs')
    positions=h.ravel()
    seq=[[p[n]['ids'][a]for a in p[n]['spans']['N']]for n in positions]
    need(all(a==c for a,c in zip(seq[::2],seq[1::2])),'name tokens')
    folder=grid.parent.MDL;key='model.embed_tokens.weight';idx='model.safetensors.index.json'
    need(file_sha(folder/idx)==q['snapshot']['hashes'][idx],'index')
    fn=read(folder/idx)['weight_map'][key]
    need(file_sha(folder/fn)==q['snapshot']['hashes'][fn],'embedding')
    with safe_open(str(folder/fn),framework='pt',device='cpu')as src0:
        weight=src0.get_tensor(key)
        w={v:weight[v].float().numpy()for v in set(itertools.chain.from_iterable(seq))}
    A=np.stack([np.mean([w[t]for t in tokens],axis=0,dtype=float) for tokens in seq])
    last=np.stack([w[tokens[-1]] for tokens in seq]);del weight,w
    a=[p[n]['name'].lower()for n in positions]
    def sparse(tokens):
        ids={};col=[];row=[]
        for ix,ls in enumerate(tokens):
            for v in ls:col.append(ids.setdefault(v,len(ids)));row.append(ix)
        return csr_matrix((np.ones(len(row)),(row,col)))
    def orient(x):
        if isinstance(x,csr_matrix):
            v=x
            shape=np.arange(len(positions)).reshape(h.shape)
            d=v[shape[i,0,0]]-v[shape[j,0,0]];t=v[shape[i,1,0]]-v[shape[j,1,0]]
            return np.repeat(d.multiply(t).sum(1).A,2,1)
        x=x.reshape(*h.shape,-1);score=np.empty((len(i),2))
        for sl0 in range(0,len(i),100):
            sl=slice(sl0,sl0+100)
            v=x[i[sl]].astype(float)-x[j[sl]]
            score[sl]=(v[:,0]*v[:,1,::-1]).sum(-1)
        return score
    words=[set(seq[u])for u in range(0,len(seq),2)]
    noOverlap=np.array([not ((words[2*a]|words[2*b])&(words[2*a+1]|words[2*b+1])) for a,b in ij])
    def grams(s):
        s='.'+s+'.'
        return [s[i:i+n]for n in (2,3)for i in range(len(s)-n+1)]
    char=sparse([grams(x)for x in a])
    scores=dict(tokens=orient(sparse(seq)),chars=orient(char),length=orient(np.array([len(x)for x in seq])),embedMean=orient(A))
    log('embeddings',1,10)
    nd=m['idx'][f[:,:,[1,4]].ravel()]
    for u,l in enumerate(LAND):
        out=np.empty((len(nd),2,5120),dtype=np.uint16)
        for r,d in enumerate([DG,OD,RD,D16]):
            loc=np.flatnonzero(nd[:,0]==r)
            if not len(loc):continue
            files15(d,['hs%d.npy'%l])
            states=np.load(d/('hs%d.npy'%l),mmap_mode='r')
            out[loc]=states[nd[loc,1]][:,[0,3]]
        if l==0:need(np.array_equal(B17(out[:,0]),last),'actual token embeddings')
        for c,kind in enumerate(['name','query']):
            scores[kind+str(l)]=orient(B17(out[:,c]))
        log('hs'+str(l),u+2,10)
    # Recover unnormalized (A-B)_sci dot (A-B)_common from the response and its training denominator.
    s=files['responses'][:,0,:,:,:,1];den=files['denominator'][:,0]
    for tag,x,w0 in zip(NAMES18[:-1],s,den):
        scores[tag]=((x[...,0]-x[...,1])*w0).sum(1)
    scores['twoUp']=orient(np.load(TR17/'local'/'projection.npz')['measured'][positions,1,:2])
    scores['final']=orient(z[f[:,:,[1,4]].ravel(),:11].astype(float).reshape(-1,11))
    scores['centerFinal']=orient(zero16(z[f[:,:,[1,4]].ravel(),:11].astype(float)))
    archive18(I18,ij=ij,noOverlap=noOverlap,**scores)
    log('compare',9,10)
    eval0=np.array([v['evaluate']for v in meta])
    tail=np.array([v['tail']for v in meta]);stable=np.array([v['stable']for v in meta])
    fit=np.stack([.5+.5*np.sign(x).mean(1)for x in scores.values()],1)
    tags=list(scores)
    summary=[];rows=[]
    for scope,mask in [('all',eval0),('clean',eval0&tail&noOverlap),('stable',eval0&stable)]:
        groups=defaultdict(list)
        for n in np.flatnonzero(mask):groups[meta[n]['family'],meta[n]['genus']].append(n)
        fam=[k[0]for k in groups];calc=np.stack([fit[ids].mean(0)for ids in groups.values()])
        draw=draw14(fam);stat=(draw@calc)/draw.sum(1)[:,None]
        for ix,tag in enumerate(tags):
            r=ci17(stat[:,ix]);inc=ci17(stat[:,ix]-stat[:,tags.index('embedMean')])
            summary.append(dict(scope=scope,method=tag,n=int(mask.sum()),genera=len(groups),families=len(set(fam)),
                score=r[0],lo=r[1],hi=r[2],vsInput=inc[0],diffLo=inc[1],diffHi=inc[2]))
    for n,v in enumerate(meta):rows.append(dict(**v,noTokenOverlap=bool(noOverlap[n]),**{t:float(x)for t,x in zip(tags,fit[n])}))
    return dict(primary=[r for r in summary if r['scope']=='clean' and r['method']in ('name20','query34','focus','embedMean','chars')],
        metric='Fraction of correctly oriented two-way matchings in two opposite layouts; ties half; genus first, family bootstrap. Selection post hoc, no identification from one name alone.'),rows,summary
if __name__=='__main__':
    stage18(I18,identity18,dict(common=SPEC18,posthoc='Within same genus and reference color. Alternative explanation for failed direct key: identities may be distinguishable as a forced choice. Dot product sign of two name-system A-B differences, correct vs swapped. Average NP->PN & PN->NP ties half. Compare mean actual input rows, sparse token/char length, fixed name-end/query landmarks, raw upstream features, B34 up, final. Clean = common last word identical and no shared token ID between union of two scientific and two common names. No window selection or claims from exploratory intervals. Both full names visible to diagnostic only.'),[N18,S18],['p4518_sources.py','p4518_neighbors.py'])
