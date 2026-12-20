"""Can observables before the answer predict another name's model scores in disjoint prompts?"""
from p4521_base import *
from scipy.sparse import csr_matrix
def gram21(strings):
    lookup={};row=[];col=[]
    for i,s in enumerate(strings):
        s='.'+s.lower()+'.'
        for n in [2,3]:
            for j in range(len(s)-n+1):
                row.append(i);col.append(lookup.setdefault(s[j:j+n],len(lookup)))
    x=csr_matrix((np.ones(len(row)),(row,col)))
    return x.toarray()
def ridge21(x,y,m,tr,te,shift):
    # No inference-time genus centering of the source feature. Center only in discovery.
    data=x-x[tr].mean(0);u=unit20(data)
    xx=u[tr].copy();yy=y[tr].copy()
    for key,g in bygen17(m,tr):
        a=[tr.index(j)for j in g]
        xx[a]=(xx[a]-xx[a].mean(0))/np.sqrt(len(g))
        yy[a]=(yy[a]-yy[a].mean(0))/np.sqrt(len(g))
    M=(u[te]@xx.T)@np.linalg.solve(xx@xx.T+np.eye(len(tr)),np.hstack([yy,yy[shift]]))
    return M[:,:11],M[:,11:]
def predict21(q,log):
    m,z,f,b0,lens,p,h,k,tr,te=setup18()
    a=np.load(V21/'local/panel.npz');X=a['x']
    ii,jj=a['pairs'].T
    i,j=np.array([te.index(u)for u in ii]),np.array([te.index(u)for u in jj])
    # Two source prompts per name NP and PN. Four target prompts each, excluding source layout.
    form=[1,4]
    train=pairing21(m,tr)
    shift=peer20(m,tr)
    F=np.load(F20/'local/panel.npz')
    feats={t:F[t]for t in ['embedding','hs12','finalV','query27']}
    feats['chars']=gram21([r['name']for r in p])
    feats['position']=np.eye(64)[[r['pos'][-1]for r in p]]
    heads=act18(29)[0]
    for tag,pair in [('heads',[14,10]),('normHeads',book(L19)['normPair'])]:
        feats[tag]=heads[:,pair].reshape(len(p),-1)
    need(book(TR17)['units'][:4]==[9998,7339,8362,15391],'units')
    vals=np.load(TR17/'local/projection.npz')['measured'][:,1,:4]
    feats['up9998']=vals[:,0:1];feats['upPair']=vals[:,:2];feats['upOther']=vals[:,2:]
    files15(D17,['b34.npz'])
    with np.load(D17/'b34.npz')as ar:
        products=B17(ar['z'][:,[9998,7339,8362,15391]])
    feats['z9998']=products[:,0:1];feats['zPair']=products[:,:2];feats['zOther']=products[:,2:]
    frozen=[12,27,29,30,34,35,39]
    # Norm-matched 0th V projection of the same final name states.
    from safetensors import safe_open
    key='model.layers.29.self_attn.v_proj.weight';scale='model.layers.29.input_layernorm.weight'
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    need(file_sha(folder/ix[key])==q['snapshot']['hashes'][ix[key]]and ix[key]==ix[scale],'V provenance')
    with safe_open(str(folder/ix[key]),framework='pt',device='cpu')as sf:
        w=sf.get_slice(key)[:128,:].float().numpy().astype(float)*sf.get_tensor(scale).float().numpy().astype(float)
    feats['otherV']=F['suffix']@w.T*(book(F20)['norms'][2]/np.linalg.norm(w))
    log('features',1,5)
    summary=[];cases=[];pan={};fit={}
    for origin,source in enumerate(['science','common']):
        for t in [1-origin,origin]:
            tag=source+'_'+['science','common'][t]
            pred=defaultdict(list)
            scales=defaultdict(list)
            for d,g in enumerate(form):
                ids=h[:,origin,d]
                true=X[:,t][:,[l for l in range(5)if l!=g]]
                target=true.mean(1)
                for name,x in feats.items():
                    good,bad=ridge21(x[ids].astype(float),target,m,tr,te,shift)
                    pred[name].append(good);pred[name+'Wrong'].append(bad)
                # A two-coordinate scalar block for comparison, no normalization to sign only.
                for name in ['z9998','up9998']:
                    v=feats[name][ids].astype(float)
                    v=(v-v[tr].mean())/max(1.e-12,v[tr].std())
                    aa,bb=train.T;mom=(v[aa]-v[bb]);dy=target[aa]-target[bb]
                    stats=np.column_stack([mom*mom,mom*dy])
                    s=np.mean([stats[r].mean(0)for k0,r in groups20(m,train)],0)
                    pred[name+'Raw'].append(v[te]*s[1:]/(1+s[0]))
                for l in frozen+['sourceAnswer']:
                    v=X[:,origin,g] if l=='sourceAnswer' else zero16(lens[l,f[:,origin,g],3].astype(float))
                    name='lens'+str(l) if isinstance(l,int)else l
                    aa,bb=train.T;dx=v[aa]-v[bb];dy=target[aa]-target[bb]
                    stats=np.column_stack([(dx*dy).sum(1),(dx*dx).sum(1)])
                    ab=np.mean([stats[r].mean(0)for k0,r in groups20(m,train)],0)
                    scale=max(0.,float(ab[0]/ab[1]))
                    scales[name].append(scale)
                    pred[name].append(v[te]*scale)
            names=list(pred);Y=np.stack([np.stack(pred[name],1)for name in names],-1)
            T=np.stack([X[te,t][:,[l for l in range(5)if l!=g]]for g in form],1)
            T=T[i]-T[j];dY=Y[i]-Y[j]
            # Compare each forecast to all four targets, never only to their average.
            den=(T*T).mean((1,2,3));cross=(T.mean(2)[...,None]*dY).mean((1,2))
            err=den[:,None]+(dY*dY).mean((1,2))-2*cross
            val,num=dist21(m,a['pairs'],np.column_stack([den,err]))
            R=1-val[:,1:]/val[:,0,None]
            for w0,name in enumerate(names):
                row=dict(source=source,target=tag.split('_')[1],model=name,**num)
                ci21(row,'R',R[:,w0])
                for key,ref in [('vsAnswer','sourceAnswer'),('vsChars','chars'),('vsOther','otherV'),('vsHeadControl','normHeads'),('vsZControl','zOther')]:
                    ci21(row,key,R[:,w0]-R[:,names.index(ref)])
                summary.append(row)
            for key,g in groups20(m,a['pairs']):
                cases.append(dict(direction=tag,family=key[0],genus=key[1],den=den[g].mean(),**dict(zip(names,err[g].mean(0)))))
            pan[tag]=Y;fit[tag]=dict(scales)
            log(tag,2+origin*2+int(t==origin),5)
    archive20(P21,**pan)
    return dict(order=names,scale=fit,limit='One observed source name and prompt only. The other 4 target prompts are never inputs. Query position = negative control. Lens and actual source answer are separate baselines. Single-coordinate unit norm ridges use sign only, see Raw for magnitude. No causal inference.'),cases,summary
if __name__=='__main__':
    stage21(P21,predict21,'Pre-exposed natural observables. P4520 was same name plus one reversed prompt. Here estimate a cross-register 4-prompt forecast from a single NP or PN input, train by discovery equal genera with ridge 1. Frozen source features, character and position, norm-matched GQA and heads, same-genus shifted training targets, actual B34 up and products, calibrated fixed lens landmarks and actual source answer. Empirical target = every separate held frame, no output given to early predictors. R>.10 and gains>.05 with positive lower vs output, static, wrong and matched controls in both name directions. No ranking-based follow-up, no steering.',[V21,A21],assets=[D17/'b34.npz',L16/'local/scores.npy',TR17/'local/projection.npz'])
