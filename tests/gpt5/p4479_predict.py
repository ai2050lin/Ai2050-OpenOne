"""Freeze impact estimates without reading new downstream outcomes."""
import p4479_paths as paths
from p4479_paths import (t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make,dataset,HEAD,base)
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='347a23698c5e681f592ba6a4d37f8cb7e526e83ebdd61063a56ea63fed67144f'
EXTRA=paths.EXTRA+['p4479_paths.py','p4476_causal.py','p4477_causal.py']
RULE=('Before intervention. Estimate terminal contribution by natural QK softmax times V for name N or organ P, '
 'only A=B28/H6 and B=B30/H5. Freeze negative sum written by those value groups; compare first-step 11 centered '
 'color score and z changes predicted by old 4476 H swaps ridge lambda .25 excluding test family fold, against '
 'zero, previous color margin and direct fixed residual estimate for B34/9998. No true colors used. Direct '
 'assumes no further change to other paths, uses true B34 post attention norm. Predict affected rows and largest '
 'competitor identity by stronger of 340 other supplied-name B34 X readouts. Require R>.10, paired gain .05 over '
 'direct z, family lower>0, top quartile captures >10pt more changes than baseline (>=20), competitor forecast '
 'when different from target first overtakes, >10pt more than old nearest with >=20 events. Exposed questions, '
 'held interventions. CPU 1200s 1GiB.')
def design():
    q=dataset(sent)
    return make(__file__,'predict','P4479 先报遮蔽物名或部位值后第 9998 单元、错认对象和颜色风险',
        '逐词值的直接写入可以预测未执行的注意力阻断对后续身份和颜色的影响。',
        '冻结两种逐词贡献，旧交换拟合与固定路径和自然分差并列。',RULE,q,
        dict(parent=REF,train=file_sha(p.train.D/'index.json'),seed=4475),EXTRA,False,[28,30,34,40],
        'Prior to interventions. Predict only. Old P4476 perturbation outcomes for regression.')
def prior():
    need(file_sha(paths.D/'index.json')==REF and read(sent.D/'main_gate.json')['passed'],'paths')
    for m in [paths,p.train,ctl]:b.prior(m)
def center(x):return p.center(x)
def weights(q):
    from safetensors import safe_open
    d=parent.MDL
    index='model.safetensors.index.json';hs=q['snapshot']['hashes']
    key='model.layers.34.post_attention_layernorm.weight'
    need(file_sha(d/index)==hs[index] and file_sha(d/'config.json')==hs['config.json'],'model')
    part=read(d/index)['weight_map'][key];need(file_sha(d/part)==hs[part],'weight')
    with safe_open(d/part,framework='pt',device='cpu') as f:w=f.get_tensor(key).float().numpy().astype(float)
    return w,read(d/'config.json')['rms_norm_eps']
def zread(x):
    v=np.load(sent.D/'main_address.npz')
    g=x@f64(v['gate_row']);u=x@f64(v['up_row'])
    return np.stack([g,u,g/(1+np.exp(-g))*u],1)
def rivals(q,S):
    nm=read(fit.D/'anchors.json')['latin'];target=np.array([nm.index(v['taxon']) for v in q['cases']])
    i=np.arange(len(S))
    old=S[i,target].copy();Z=S.copy();Z[i,target]=-np.inf
    return np.c_[old,old-Z.max(1),Z.argmax(1)]
def identify(q,x):
    return rivals(q,x@np.load(ctl.D/'X.npy').reshape(2,340,5120).sum(0).T)
def old_data():
    u=r.fc.data()['cases'];fam=np.array([t0.fold(v['family']) for v in u])
    H=p.train.ARMS.index('H')
    y=center(np.load(p.train.D/'scores.npy'))
    z=f64(np.load(p.train.D/'block34.npz')['z'])
    acts=[]
    for l in HEAD:
        old=f64(np.load(nat.D/f'main_{l}.npz')['head'])[:,:128]
        acts.append(old[np.arange(len(u))^1]-old)
    return fam,acts,np.c_[y[:,H]-y[:,0],z[:,H]-z[:,0]]
def project(u,w,eps):return u*w/np.sqrt((u*u).mean(1,keepdims=True)+eps)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('forecast',0,4)
    w,eps=weights(q);data=np.load(sent.D/'main_address.npz')
    orig=f64(data['x']);res=f64(np.load(sent.D/'main_B34.npz')['post'])
    pre=project(res,w,eps)
    need(np.linalg.norm(pre-orig)/np.linalg.norm(orig)<.01,'scale')
    fam,acts,Y=old_data();fold=np.array([t0.fold(v['family']) for v in q['cases']])
    raw=np.load(sent.D/'main_base.npz')['scores'];old=center(raw);lead=old.argmax(1);i=np.arange(len(old))
    eligible=(b.color(raw,q)==lead)&(p.margin(old,old)[0]>0)
    log('prior',1,4)
    out=dict(weight=w,eps=eps,identity=identify(q,orig),natural=old,eligible=eligible,lead=lead,margin=p.margin(old,old)[0])
    for j,(tag,key) in enumerate([('N',2),('P',3)]):
        change=[];delta=np.zeros_like(orig)
        for l in HEAD:
            a,v,region=paths.source(l)
            h=-((a[:,:1]*(region==key)[:,None])@v)[:,0]
            o=f64(np.load(paths.D/f'qkv{l}.npz')['o'])[:,:128]
            delta+=h@o.T;change.append(h)
        pred=np.empty((len(old),12))
        for k in np.unique(fold):
            train=fam!=k;test=fold==k
            norms=[np.sqrt(np.mean((x[train]**2).sum(1))) for x in acts]
            X=np.hstack([x[train]/z for x,z in zip(acts,norms,strict=True)])
            T=np.hstack([x[test]/z for x,z in zip(change,norms,strict=True)])
            pred[test]=T@np.linalg.solve(X.T@X+.25*np.eye(X.shape[1]),X.T@Y[train])
        step=project(res+delta,w,eps)-pre
        out[tag+'head']=np.stack(change,1);out[tag+'pred']=pred
        out[tag+'direct']=zread(orig+step)-zread(orig)
        out[tag+'identity']=identify(q,orig+step)
        out[tag+'risk']=p.margin(old,old+pred[:,:11])[0]
        log(tag,j+2,4)
    np.savez(D/'locked.npz',**out);log('done',4,4)
def score(q,s,first):
    data=dict(np.load(D/'locked.npz'));names=read(lock.D/'names.json')
    tab=[];stats=[]
    for tag in ['N','P']:
        for i,u in enumerate(q['cases']):
            x=data['identity'][i];y=data[tag+'identity'][i]
            tab.append(dict(id=u['case_id'],name=u['noun'],field=u['field'],arm=tag,
                competitor=names[int(x[2])],guess=names[int(y[2])],original=float(x[1]),predicted=float(y[1]),
                eligible=bool(data['eligible'][i]),lead=float(data['margin'][i]),risk=float(data[tag+'risk'][i]),
                dz=float(data[tag+'pred'][i,-1]),direct=float(data[tag+'direct'][i,-1])))
        stats.append(dict(arm=tag,n=len(q['cases']),eligible=int(data['eligible'].sum()),
            old_ok=int((data['identity'][:,1]>0).sum()),forecast=int((data[tag+'identity'][:,1]>0).sum())))
    return dict(lock=file_sha(D/'locked.npz'),results=stats),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
