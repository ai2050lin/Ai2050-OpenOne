"""Unchanged 4 pre-specified endpoints and exploratory per-domain ledger."""
from p4733_panel import *
def center(x):return x-x.mean(-1,keepdims=True)
def sq(x):return (x*x).sum(-1)
def reduction(x,y):
    return float(100*(1-x.sum()/y.sum())) if y.sum()>1e-10 else None
def cells(tag):
    d=R/tag
    for p,h in read(d/'done.json').items():assert sha(d/p)==h
    doc=read(R/f'{tag}.json');rr=doc['rows']
    S=np.load(d/'scores.npz');L=S['logits'].astype(float);T=S['tokens'][:,:,0];kl=S['kl']
    a=read(d/'arms.json')
    assert L.shape==(len(a),1060,11)and len(set(a))==len(a)
    assert np.isfinite(L).all()and np.isfinite(kl).all()
    U=np.load(d/'routes.npz');z=U['prod'].astype(float);gu=U['gu'].astype(float)
    C=np.array(doc['cols']).ravel()
    idx=np.arange(len(rr));gold=np.array([r['gold']for r in rr]);Y=L.argmax(-1)
    ok=(Y[0]==gold)&(np.sort(L[0])[:,-1]>np.sort(L[0])[:,-2])
    four=ok.reshape(-1,4).all(1).repeat(4)
    disjoint=(~np.array([r['overlap']for r in rr])).reshape(-1,4).all(1).repeat(4)
    plant=idx<800;food=(idx>=800)&(idx<1056)
    strata={'plant':plant,'food':food,'eligible':plant&four,'eligible_no_overlap':plant&four&disjoint,
            'disjoint':plant&disjoint,'anchor':idx>=1056,'food_A':food&np.array([r['kind']=='A'for r in rr]),
            'food_eligible':food&four,'food_A_eligible':food&four&np.array([r['kind']=='A'for r in rr])}
    for kind in ['food','plant']:
        strata[kind+'_white']=strata[kind]&(gold==9)
        strata[kind+'_other']=strata[kind]&(gold!=9)
    delta=center(L-L[0])
    err=sq(delta);e=dict(zip(a,err))
    result={'cells':U['ix'][:3].tolist(),'primary':{},'masks':{},'labels':a}
    bidx=np.random.default_rng(4733).integers(200,size=(10000,200))
    for key,x,y in [('head','NR','control'),('rescue','NR','NRtri'),('alias','C','C_altD'),('forecast','pred_mean','pred_h14')]:
        effect=(e[x]-e[y])[:800].reshape(200,4).mean(-1)
        lo,hi=np.quantile(effect[bidx].mean(-1),[.025/12,1-.025/12])
        result['primary'][key]=[float(effect.mean()),float(lo),float(hi)]
    # Signed effects of turning OFF cells; Mobius decomposition of all eight interventions
    parts=[]
    for k in range(8):
        v=delta[k].copy()
        for j in range(k):
            if (j&k)==j:v-=parts[j]
        parts.append(v)
    assert abs(sum(parts)-delta[7]).max()<1e-6
    aliasD=(z[0]-z[0,idx^1])*.5
    W=U['down'].astype(float)
    raw=aliasD@W.T
    pd=np.load(d/'forecast.npz')['h14'][:,:32].astype(float)
    pr=((pd-pd[idx^1])*.5)@W.T
    for name,b in strata.items():
        rec={'n':int(b.sum()),'n4':int(b.reshape(-1,4).all(1).sum()),'arms':{}}
        result['masks'][name]=rec
        if not b.any():continue
        for i,arm in enumerate(a):
            wrong=T[i]!=T[0];cut=T[0]!=T[a.index('all32')]
            rec['arms'][arm]=dict(E=float(err[i,b].mean()),KL=float(kl[i,b].mean()),flip=int(wrong[b].sum()),correct=int((Y[i,b]==gold[b]).sum()),full=int((T[i,b]==C[gold[b]]).sum()),rescued=int((b&cut&~wrong).sum()),damage=int((b&~cut&wrong).sum()))
        def red(arm,ref):return reduction(e[arm][b],e[ref][b])
        def relative(x):return float(np.sqrt(sq(x[b]).sum()/max(e['cut7'][b].sum(),1e-10)))
        rec['factor']={'nonadd':relative(delta[7]-delta[1]-delta[2]-delta[4]),'third':relative(parts[7]),
                    'pair':[relative(parts[k])for k in (3,5,6)],'energy':[float(np.sqrt(e[k][b].mean())) for k in ('cut1','cut2','cut4','cut7','rest','all32')]}
        rec['recover']={u:red(u,v)for u,v in [('C_altD','C'),('C_negD','C'),('C_h0','C'),('C_h8','C'),('C_h14','C'),('C_alt14','C'),('othername','wrong'),('pred_h14','pred_mean'),('pred_h0','pred_mean'),('pred_h8','pred_mean'),('NRtri','NR'),('NRgroup','NR'),('NRrest','NR'),('NRctrl','NR'),('alltri','all'),('allgroup','all'),('mlp_locked','cut7'),('att_locked','cut7')]}
        rec['alignment']={}
        for key,targ in [('alt',raw[idx^2]),('h14',pr)]:
            rec['alignment'][key]=dict(cos=float((raw[b]*targ[b]).sum()/np.sqrt(sq(raw[b]).sum()*sq(targ[b]).sum()+1e-12)),gain=reduction(sq(raw[b]-targ[b]),sq(raw[b])))
        rec['routeRMS']=np.sqrt(((z[:,b,:3]-z[0,b,:3])**2).mean(1)).tolist()
        rec['GUgain']=(np.sqrt(((gu[:,b]-gu[0,b])**2).mean(1))).tolist()
        rec['inputRMS']=np.sqrt((z[0,b,:3]**2).mean(0)).tolist()
    result['example']=[]
    for j in range(1056,1060):
        result['example'].append(dict(part=rr[j]['part'],natural=gu[0,j].tolist(),z=z[:,j,:3].tolist(),margins={arm:[float(L[i,j,9]),float(L[i,j,4]),float(L[i,j,9]-L[i,j,4]),int(T[i,j])]for i,arm in enumerate(a)}))
    write(R/f'{tag}_results.json',result)
    # last-query attention head maps, projected onto the three cells' two inputs
    H=U['H'][:,256:].astype(float);rms=U['rms'][0,:,0].astype(float)
    with (R/f'{tag}_heads.csv').open('w',encoding='utf8',newline='')as fh:
        w=csv.writer(fh);w.writerow(['block','head','role','train_score','train_length',*[f'{kind}_{key}{i}' for kind in ['plant','food']for key in ['g','u'] for i in range(3)]])
        for k,(h,m) in enumerate(U['chosen']):
            for j in range(H.shape[2]):
                fields=[]
                for b in (plant,food):
                    v=H[k,b,j]/rms[b,None]
                    fields.extend(np.sqrt((v*v).mean(0)))
                w.writerow([k,j,'measured' if k<14 else 'selected' if j==h else 'control' if j==m else 'other',*U['stats'][k,:,j],*fields])
    print(tag,result['primary'],flush=True)
    for name in ['plant','food','eligible','eligible_no_overlap','food_A_eligible']:
        b=result['masks'][name]
        print(name,b['n4'],[round(b['recover'][v],2)for v in ['C_altD','C_h14','othername','pred_h14','NRtri','NRgroup']]if b['n'] else None)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:cells(tag)
