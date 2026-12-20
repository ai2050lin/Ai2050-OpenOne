"""Native decomposition of attention heads and MLP columns onto B34 up projections."""
from p4518_base import *
METHODS=['focus','static','energy','random','oldrows','history','dense']
def act18(l):
    att=l<31
    with np.load(D17/('b%d.npz'%l))as ar:
        a=B17(ar['head' if att else 'z'])
        norm=ar['hnorm' if att else 'norm'].astype(float)
    return a.reshape(len(a),len(norm),-1),norm
def sources18(q,log):
    from safetensors import safe_open
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    W=load17(q)[0][1,:4]
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    t=np.load(TR17/'local'/'projection.npz');raw=t['raw'][:,:,1,:4];invR=t['norms'][-1]
    fit=bygen17(m,tr);wt=np.zeros(len(h))
    for _,i in fit:wt[i]=1/len(i)/len(fit)
    need(abs(wt.sum()-1)<1.e-10 and not wt[te].any(),'fit')
    rng=np.random.default_rng(4518);corn=next(i for i,v in enumerate(m['a'])if v['taxon']=='Cornus mas')
    proj=np.zeros((len(p),len(METHODS),2,4))
    checked=set();pieces=[];err=[];scores=[];index=[];allwrites=[];layerErr=[];selected={}
    for l in range(28,34):
        att=l<31;key='model.layers.%d.'%l+('self_attn.o_proj.weight' if att else 'mlp.down_proj.weight')
        shard=ix[key]
        if shard not in checked:
            need(file_sha(folder/shard)==q['snapshot']['hashes'][shard],'shard')
            checked.add(shard)
        a,norm=act18(l)
        with safe_open(str(folder/shard),framework='pt',device='cpu') as src0:
            D=src0.get_tensor(key).float().numpy()
            w=(W@D).T.reshape(*a.shape[1:],4)
            del D
        wi=np.einsum('ncd,cdt->nct',a,w,optimize=False,dtype=float) if att else None
        def project(j):
            if att:return wi[:,j].sum(1)
            return a[:,j,0].astype(float)@w[j,0]
        val=wi.sum(1) if att else a[:,:,0].astype(float)@w[:,0]
        r=2*l+int(not att);truth=raw[r+1]-raw[r];res=truth-val
        layerErr.append(dict(block=l,residual=float(np.linalg.norm(res)/np.linalg.norm(truth)),absMax=float(abs(res).max())))
        err.append(res);allwrites.append(val)
        delta=(a[h[tr,0]].astype(float)-a[k[tr,0]])
        dz=(delta**2).sum(-1).mean(1)
        energy=wt[tr]@dz
        if att:
            dx=wi[h[tr,0]]-wi[k[tr,0]]
            relevance=np.einsum('i,ilct->ct',wt[tr],dx**2)/2
        else:relevance=energy[:,None]*w[:,0]**2
        score=np.stack([relevance[:,:2].sum(1),(w[:,:,:2]**2).sum((1,2)),energy*norm**2,
            rng.random(len(norm)),relevance[:,2:].sum(1)],0)
        ci=np.einsum('lcd,cdt->lct',a[h[corn,0]].astype(float)-a[k[corn,0]],w)
        pieces.append(ci)
        if att:
            scores.append(score);index.append(wi)
        else:
            choice=[]
            for i,tag in enumerate(METHODS):
                j=(np.arange(len(norm)) if tag=='dense' else np.argsort(-score[0 if tag=='history' else i],kind='stable')[:128])
                if tag!='dense':choice.append(j)
                proj[:,i,1]+=val if tag=='dense' else project(j)
            selected['b%d'%l]=np.stack(choice)
        log('project'+str(l),l-27,7)
    wi=np.concatenate(index,1);score=np.concatenate(scores,1)
    heads=[]
    for i,tag in enumerate(METHODS):
        j=(np.arange(120) if tag=='dense' else np.array([6,85])if tag=='history' else np.argsort(-score[i],kind='stable')[:2])
        if tag!='dense':heads.append(j)
        proj[:,i,0]=wi[:,j].sum(1)
    selected['heads']=np.stack(heads)
    need(max(v['residual']for v in layerErr)<.10,'projection accuracy')
    scale=(invR[h]+invR[k])*.5;err=np.stack(err,1)
    archive18(S18,proj=proj,err=err,headsAll=wi,train=np.array(tr),test=np.array(te),cornus=np.concatenate(pieces,1),**selected)
    rows=[];details=[];checks=[]
    trans={(v['taxon'],v['role'],v['layout'],int(v['unit'])):v for v in readcsv16(TR17)if v['role']!='syn'}
    for u,unit in enumerate(TST[:2]):
        for d,form in enumerate(['NP','PN']):
            for kind,block in enumerate(['H','M']):
                a0=np.concatenate(pieces[kind*3:kind*3+3],1)[d,:,u]*scale[corn,0,d]
                width=[40,17408][kind]
                ids=heads[0] if not kind else np.concatenate([selected['b%d'%l][0]+(l-31)*width for l in range(31,34)])
                for rank,j in enumerate(np.argsort(-abs(a0),kind='stable')[:16]):
                    details.append(dict(taxon='Cornus mas',unit=unit,form=form,kind=block,rank=rank+1,layer=28+3*kind+j//width,
                        index=j%width,dUp=a0[j],inPanel=bool(j in ids),all=a0.sum(),positive=a0[a0>0].sum(),negative=a0[a0<0].sum()))
            for i,v in enumerate(m['a']):
                for name,role in enumerate(['taxon','common']):
                    r=trans[v['taxon'],role,form,unit]
                    start=k[i,name,d];end=h[i,name,d];sc=scale[i,name,d]
                    y=(proj[end,:,:,u]-proj[start,:,:,u])*sc
                    res=(err[end,:,u]-err[start,:,u]).reshape(2,3).sum(1)*sc
                    checks.append(max(abs(y[-1]+res-np.array([float(r[x])for x in ['att28','mlp31']]))))
                    rows.append(dict(taxon=v['taxon'],role=role,form=form,unit=unit,fold='train' if i in tr else 'evaluate',
                         up=r['dUp'],scoreTerm=r['term'],headFull=y[-1,0],headRound=res[0],mlpFull=y[-1,1],mlpRound=res[1],
                         head2=y[0,0],historical2=y[5,0],mlp384=y[0,1],remaining=float(r['dUp'])-sum(y[-1])-sum(res)))
    need(max(checks)<1.e-8,'agreement')
    return dict(maxError=float(max(checks)),blocks=layerErr,discovery=len(tr),evaluation=len(te),cornusEvaluation=corn in te,
        heads={tag:[[28+int(j)//40,int(j)%40] for j in s]for tag,s in zip(METHODS,heads)},
        first8={k:v[0,:8].tolist()for k,v in selected.items()if k!='heads'}),rows,details
if __name__=='__main__':
    stage18(S18,sources18,dict(common=SPEC18,closure='Each layer raw RMS error <10%, paired totals plus explicit numerical remainder match P4517 within 1e-8. Natural magnitudes use measured symmetric inverse RMS only here. Absolute ranks for Cornus descriptive.'))
