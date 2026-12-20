"""Dissect pair assignment and single-name retrieval in B29. Post hoc old materials."""
from p4518_identity import *
R18=BASE18/'route_fixed'
def routes18(q,log):
    from safetensors import safe_open
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    pairs,meta=pairs18(q,m,z,f,b,te)
    S=np.load(S18/'local'/'panel.npz');I=np.load(I18/'local'/'panel.npz')
    folder=grid.parent.MDL;config=read(folder/'config.json')
    need(file_sha(folder/'config.json')==q['snapshot']['hashes']['config.json'] and (config['num_attention_heads'],config['num_key_value_heads'])==(40,8),'heads')
    key='model.layers.29.self_attn.o_proj.weight'
    shard=read(folder/'model.safetensors.index.json')['weight_map'][key]
    need(file_sha(folder/shard)==q['snapshot']['hashes'][shard],'shard')
    j=S['heads'][0]-40;need(list(j)==[14,10],'panel')
    W=load17(q)[0][1,:2]
    with safe_open(str(folder/shard),framework='pt',device='cpu') as src0:
        w=np.concatenate([src0.get_slice(key)[:,128*int(u):128*(int(u)+1)].float().numpy()for u in j],1)
    P=(W@w).T;Q=np.linalg.qr(P)[0]
    a=act18(29)[0][h].astype(float)
    whole=a[:,:,:,j,:].reshape(*h.shape,-1)
    sends=whole@Q;other=whole-sends@Q.T
    error=float(abs(whole@P-S['headsAll'][h][:,:,:,j+40,:2].sum(3)).max())
    orth=float(abs(other@P).max())
    need(max(error,orth)<1e-8 and np.linalg.matrix_rank(P)==2,'two-row image')
    log('subspace',1,4)
    variants=dict(heads=whole,plane=sends,null=other,direct=whole@P,all29=a.reshape(*h.shape,-1),
        group=a[:,:,:,10:15,:].reshape(*h.shape,-1),siblings=a[:,:,:,11:14,:].reshape(*h.shape,-1))
    for u in range(10,15):variants['head'+str(u)]=a[:,:,:,u]
    for layer,head in [(28,6),(30,5)]:
        variants['old'+str(layer)]=act18(layer)[0][h][:,:,:,head,:].astype(float)
    variants['oldPair']=np.concatenate([variants['old28'],variants['old30']],-1)
    variants['up']=np.load(TR17/'local'/'projection.npz')['measured'][h][:,:,:,1,:2].astype(float)
    # Fast exhaustive control of native same-layer two-head choices. No re-selection.
    i,j=pairs.T
    def oriented(x):
        v=x[i]-x[j]
        return (v[:,0]*v[:,1,::-1]).sum(-1)
    def quality(x):return .5+.5*np.sign(x).mean(1)
    dot=np.stack([oriented(a[:,:,:,u])for u in range(40)],2)
    need(np.array_equal(quality(dot[:,:,10]+dot[:,:,14]),quality(I['heads'])),'native projection check')
    match={tag:quality(oriented(x)) for tag,x in variants.items()}
    for tag in ['chars','length','embedMean','query27','query34']:match[tag]=quality(I[tag])
    combo=list(itertools.combinations(range(40),2));u,v=np.array(combo).T
    grid0=quality(dot[:,:,u]+dot[:,:,v])
    visible=np.array([r['evaluate']for r in meta])
    clean=visible & I['noOverlap'] & np.array([r['tail']for r in meta])
    tie=clean & (match['chars']==.5)
    log('panels',2,4)
    summary=[];controls={}
    for name,mask in [('all',visible),('clean',clean),('charsTie',tie)]:
        groups=defaultdict(list)
        for l in np.flatnonzero(mask):groups[meta[l]['family'],meta[l]['genus']].append(l)
        fam=[k[0]for k in groups];tags=list(match)
        fit=np.stack(list(match.values()),1)
        val=np.stack([fit[ids].mean(0)for ids in groups.values()])
        gridstat=np.mean([grid0[ids].mean(0) for ids in groups.values()],0)
        main=gridstat[combo.index((10,14))]
        controls[name]=dict(choices=len(combo),median=float(np.median(gridstat)),tieOrBetter=int((gridstat>=main-1e-9).sum()),best=float(gridstat.max()),focus=float(main))
        draws=draw14(fam);stat=(draws@val)/draws.sum(1)[:,None]
        for j0,tag in enumerate(tags):
            row=dict(scope=name,method=tag,n=int(mask.sum()),genera=len(groups),families=len(set(fam)))
            for label,x in [('score',stat[:,j0]),('headsMinus',stat[:,0]-stat[:,j0])]:
                row[label],row[label+'Lo'],row[label+'Hi']=ci17(x)
            summary.append(row)
    # One source science name, other layout common name. No peer subtraction or color-based selection.
    # Fit centering with 18 discovery families only. Report every same-genus candidate in test.
    candidates=bygen17(m,te);rows=[];probes={}
    for tag,x in variants.items():
        centered=x-x[tr].mean(0)
        centered/=np.maximum(1.e-15,np.linalg.norm(centered,axis=-1,keepdims=True))
        scores=[];chance=[]
        for (fam,gen),idx in candidates:
            need(len(idx)>1,'gallery')
            loc=centered[idx]
            sim=np.einsum('idk,jdk->dij',loc[:,0],loc[:,1,::-1])
            correct=np.diagonal(sim,axis1=1,axis2=2)
            best=sim.max(-1);win=(correct==best)/np.sum(sim==best[...,None],axis=-1)
            scores.append(float(win.mean()));chance.append(1/len(idx))
            for r,n in enumerate(idx):
                a0=m['a'][n];alt=sim[:,r].copy();alt[:,r]=-np.inf
                picks=idx[np.argmax(sim[:,r],axis=1)]
                rows.append(dict(taxon=a0['taxon'],common=a0['common'],genus=gen,family=fam,method=tag,n=len(idx),
                    NPtoPN=win[0,r],PNtoNP=win[1,r],gapNP=correct[0,r]-alt[0].max(),gapPN=correct[1,r]-alt[1].max(),
                    pickNP=m['a'][picks[0]]['common'],pickPN=m['a'][picks[1]]['common']))
        fam=[a[0] for a,idx in candidates]
        probes[tag]=ci16(scores,fam)
        probes['chance']=ci16(chance,fam)
    log('gallery',3,4)
    archive18(R18,basisQ=Q,effective=P,headDot=dot,combo=np.array(combo),**match)
    return dict(error=error,null=orth,controls=controls,gallery=probes,n=len(te),genera=len(candidates),families=len(set(fam)),
        limitation='Discovery-centering with given genus candidate list. Test-name features available only on gallery side. Matched candidates, no independent semantic verification.'),rows,summary
if __name__=='__main__':
    stage18(R18,routes18,dict(common=SPEC18,posthoc='B29 heads 14/10, concatenate 256 components before O. Split into span of O-transposed effective B34 up rows 9998/7339 and its complement. Orthogonal check <=1e-8, no propagation test. Evaluate same 799 pairs, char ties and all; compare all 780 two-head choices without choosing a replacement. Separately given one species scientific name, search all same-genus common names (no answer colors) via centered cosine in opposite layout. Equal genus; oracle candidate group, no single-entity editing.'),[I18,N18,S18],['p4518_sources.py','p4518_neighbors.py','p4518_identity.py'])
