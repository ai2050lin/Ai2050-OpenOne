"""Resample by target category. Derive interaction ground truth independently from stored scores."""
from p4665_predict import *
import csv
words=read(prev/'words.json')
panel=read(B/'panel.json')['triples']
N=len(panel)
cats=np.array([words[i]['group'] for i,_,_ in panel])
levels=np.unique(cats)
counts=np.random.default_rng(4665).multinomial(len(levels),np.ones(len(levels))/len(levels),5000)
boot=counts@(levels[:,None]==cats[None])
def ci(v,mask=None):
    valid=np.ones_like(v,dtype=bool) if mask is None else mask
    vv=valid.reshape(N,-1)
    n=vv.sum(1)
    a=np.where(vv,v.reshape(N,-1),0).sum(1)/np.maximum(1,n)
    w=boot[:,n>0]
    b=a[n>0]
    den=w.sum(1)
    return [float(b.mean()),*np.percentile((w@b)[den>0]/den[den>0],[2.5,97.5]).tolist()]
def score(tag):
    for k,h in read(B/(tag+'_lock.json')).items():assert sha(ROOT/k)==h
    doc,d=get(tag)
    z=np.load(d/'scores.npz')
    clean=z['clean'].astype(float)
    y=z['y'].astype(float)
    rows=doc['rows']
    arms=doc['arms']
    rec=np.array([a['rec']for a in arms]);donor=np.array([a['donor']for a in arms])
    gold=np.array([words[r['obj']]['gold']for r in rows])
    assert np.array_equal(gold[rec],gold[donor])
    def pick(mode):return np.flatnonzero([a['mode']==mode for a in arms])
    # anchored difference
    delta=y-clean[rec]
    v=delta-delta[:,np.arange(len(rec)),gold[rec],None]
    rms=np.linalg.norm(v,axis=-1)/np.sqrt(10)
    modes=['alias','peerX','farX','peer','far']
    ids=np.stack([pick(m) if m!='far' else pick(m)[::9]for m in modes])
    assert all(np.array_equal(h,rec[ids[0]])for h in rec[ids])
    assert (clean[rec[ids]].argmax(-1)==gold[rec[ids]]).all()
    err=rms[0,ids]
    at=err[0];px=err[1];fx=err[2];p=err[3];f=err[4]
    out=dict(error={m:ci(e) for m,e in zip(modes,err)},
        changed={m:int((y[0,i].argmax(-1)!=gold[rec[i]]).sum())for m,i in zip(modes,ids)})
    out['contrast']={m:ci(e)for m,e in dict(identity=px-at,categoryX=fx-px,category=f-p,language_peer=px-p,
        language_far=fx-f,alias_vs_local_peer=p-at,interact=(fx-px)-(f-p)).items()}
    out['wins']={m:int((e.reshape(N,2).mean(1)>0).sum()) for m,e in [('identity',px-at),('categoryX',fx-px),('category',f-p)]}
    out['languages']=[np.round(err[:,l::2].mean(1),5).tolist()for l in [0,1]]
    # Both languages in the target and the external donor are fully crossed. Center the four signed responses.
    def diffs(same,cross):
        x=v[0,ids[same]].reshape(N,2,11)
        u=v[0,ids[cross]].reshape(N,2,11)
        # [en/en, en/zh, zh/en, zh/zh]
        a,b,c,e=x[:,0],u[:,0],u[:,1],x[:,1]
        X=np.stack([a+b+c+e,a+b-c-e,a-b+c-e,a-b-c+e])/4
        energy=(X**2).sum((1,2))
        assert np.allclose(energy.sum(),((x*x+u*u).sum())/4)
        return (energy/energy.sum()).tolist()
    out['language_energy']={'peer':diffs(3,1),'far':diffs(4,2)}
    out['geometry']={}
    for h in [0,4,8]:
        early=np.load(d/f'early{h}.npy')[:,0].astype(float)
        a=unit(early)
        cos=(a[rec[ids]]*a[donor[ids]]).sum(-1)
        out['geometry'][str(h)]={'cos':cos.mean(1).tolist(),'alias_over_peerX':ci(cos[0]-cos[1]),'peerX_over_farX':ci(cos[1]-cos[2])}
    I=pick('far').reshape(N*2,9)
    base=rms[0,I]
    rescue=base-rms[2,I]
    adj=base-rms[8,I]
    end=base-rms[4,I]
    hit=clean[rec[I]].argmax(-1)==gold[rec[I]]
    donorhit=clean[donor[I]].argmax(-1)==gold[donor[I]]
    ok=hit.all(1)&donorhit.all(1)
    out['frames']=dict(target=hit.sum(0).tolist(),pair=(hit&donorhit).sum(0).tolist(),matched=int(ok.sum()),items=int(ok.reshape(N,2).any(1).sum()),
        base=base.mean(0).tolist(),rescue=rescue.mean(0).tolist(),adj=adj.mean(0).tolist(),end=end.mean(0).tolist(),
        rate=(rescue.mean(0)/base.mean(0)).tolist())
    effects=dict(early=rescue[:,1]-adj[:,0],late=rescue[:,0]-adj[:,1],
        role=((rescue-adj)[:,0]+(rescue-adj)[:,1])/2,second=((rescue-adj)[:,0]-(rescue-adj)[:,1])/2,
        pre=rescue[:,3]-rescue[:,2],post=rescue[:,4]-rescue[:,2],hue_pre=rescue[:,6]-rescue[:,5],hue_post=rescue[:,7]-rescue[:,5],
        insert_pre=rescue[:,0]-rescue[:,3],insert_post=rescue[:,1]-rescue[:,4],
        color_hue=rescue[:,2]-rescue[:,5],role_rep=rescue[:,8]-adj[:,8])
    out['effects']={m:ci(val)for m,val in effects.items()}
    if ok.sum():out['matched']={m:ci(val,ok)for m,val in effects.items()}
    with (B/(tag+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as h:
        writer=csv.writer(h)
        writer.writerow(['target','peer_name','far_name','language','class',*modes,'ok9',*['attribute_'+str(k)for k in range(9)],*effects.keys()])
        for i,(obj,j,k) in enumerate(panel):
            for l in [0,1]:
                ix=2*i+l
                writer.writerow([*[words[a]['names'][l]for a in [obj,j,k]],l,cats[i],*err[:,ix],ok[ix],*rescue[ix],*[val[ix]for val in effects.values()]])
    pred=np.load(B/(tag+'_pred.npz'))
    assert np.array_equal(pred['idx'],np.stack([rec[I.ravel()],donor[I.ravel()]],1))
    Y=y[:,I.ravel()]
    target=np.stack([Y[3]-Y[2]-(Y[1]-Y[0]),Y[5]-Y[4]-(Y[1]-Y[0]),Y[6]-Y[4]-(Y[2]-Y[0])],1)
    target-=target.mean(-1,keepdims=True)
    def test(subset,strict):
        t=target[subset].reshape(N,2,-1,33)
        p=pred['pred'][strict][:,subset].reshape(len(methods),N,2,-1,33)
        assert np.isfinite(p).all()
        sse=np.sum((p-t)**2,(2,3,4))
        def ratio(a,b):
            return [float(1-a.sum()/b.sum()),*np.percentile(1-(boot@a)/(boot@b),[2.5,97.5]).tolist()]
        def within(x):
            c=x.copy()
            for family in levels:
                ind=cats==family
                c[:,ind]-=c[:,ind].mean(1,keepdims=True)
            return (c*c).sum((2,3,4))
        indiv=within(p-t)
        return {m:dict(R=ratio(sse[k],sse[0]),vs_form=ratio(sse[k],sse[2]),indiv=ratio(indiv[k],indiv[0]))
            for k,m in enumerate(methods)}
    out['forecast']={str(strict):{str(q):test(pred['frames']==q,strict)for q in [0,8]}for strict in [0,1]}
    write(B/(tag+'_report.json'),out)
    print(tag,'cross',np.round(err.mean(1),4),out['wins'],out['language_energy'])
    print('contrast',list(out['contrast']),np.round(list(out['contrast'].values()),4))
    print('frames',out['frames']['target'],out['frames']['matched'],np.round(out['frames']['rate'],3))
    print('effects',list(effects),np.round(list(out['effects'].values()),4))
    for strict in [0,1]:
        for q in [0,8]:
            r=out['forecast'][str(strict)][str(q)]
            print(strict,q,np.round([r[m]['R'][0]for m in methods],4),'joint',np.round(list(r['joint'].values()),4))
if __name__=='__main__':
    check_write(B,1<<27)
    with threadpool_limits(limits=2):score(sys.argv[1])
