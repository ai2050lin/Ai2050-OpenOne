"""Prospective P4475 predictor. No selecting on naturally correct pairs or on intervention outcomes."""
import p4475_natural as nat
from p4475_natural import (p,BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,
     floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,Counter,Tokenizer)
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='c4ee46d7dbb0613673496c69bb6427c91d6c8ee533e0ce2027131074c4ab8f0c'
RULE=('New P4475 same-genus dyads, no conditioning on success for behavioural statistics. Train paired differences '
 'on one order, test reversed, omit entire test family. Target: centered 11 logit or U9998 contrast, '
 'not truth. Score against external competing reference color direction separately. No labels as features. '
 'Signed kernel ridge through origin lambda=.25 mean training squared length. Compare mean noun input, hs12/28/32 '
 'query, A=B28/H6 B=B30/H5 and next heads, C=B30/U5711 D=B31/U2063 gates, up and products, joint equal branch '
 'weight scaled by mean training trace. Primary A+B vs adjacent and embedding: R>=.10 on outside-selection-family '
 'different pairs, >=.05 advantage with genus lower>0 on squared errors. Report all pairs incl invalid. '
 'Exploratory damage predictor before swapping both heads: approximate donor shift using estimated natural '
 'head-based difference, pre-identify largest quarter risk among strict same hue using raw gap and predicted '
 'competing-group margin change; compare to raw gap. >=10 losses and >=.10 recall improvement needed. '
 'Before conditioning on success compare actual assignment of both closed words vs flipped reference and '
 'signed paired hue score direction, both orders, whole-genus sign reversal Monte Carlo 20000 seed4475 one-sided. '
 'On outside families require >0 lower95 and p<.05 for paired closed-word advantage. Exchangeability approximate. '
 'No causal or blind claim. 4000 bootstrap by genus seed4475 CPU 1000s disk1GiB.')
def data():
    q=read(nat.D/'questions.json')
    return dict(q,cases=[dict(x,index=i) for i,x in enumerate(v for v in q['cases'] if v['stage']=='main')])
def design():
    q=data()
    return make(__file__,'forecast','P4475 未筛正确题的同属颜色分数与 9998 预报',
      '固定候选头能跨科跨语序预报属内颜色反应。','同对作差，排除全科，区分模型偏好、外部标签与误伤。',RULE,
      q,dict(natural=REF,ridge=.25,seed=4475),['p4475_natural.py'],False,list(range(35)),
      'Paired natural observations only, nominate nothing new.')
def prior():
    need(file_sha(nat.D/'index.json')==REF and read(nat.D/'conclusion.json')['main']['passed'],'natural')
    b.prior(nat);nat.prior()
def ci(x,group):
    y,labels=np.unique(group,return_inverse=True)
    if not len(y):return [None]*3
    total=np.bincount(labels,weights=x);size=np.bincount(labels)
    ids=np.random.default_rng(4475).integers(len(y),size=(4000,len(y)))
    z=total[ids].sum(1)/size[ids].sum(1)
    return [float(np.mean(x)),*np.quantile(z,[.025,.975]).tolist()]
def arrays(rows):
    nrows=len(rows)
    need(nrows%4==0 and all((x['order']=='NP')==(i%4<2) and x['pair']==rows[i^3]['pair']
       and x['genus']==rows[i^1]['genus'] for i,x in enumerate(rows)),'shape')
    raw=np.load(nat.D/'main_base.npz')['scores'].astype(float)
    s=raw[:,:11];s=s-s.mean(1,keepdims=True)
    z=floats(np.load(nat.D/'main_B34.npz')['product'][:,9998])
    return raw,np.column_stack([s,z])
def features(rows):
    with np.load(nat.D/'embeddings.npz') as f:table=dict(zip(f['keys'],floats(f['vectors'])))
    yield 'embedding',np.stack([np.mean([table[r['ids'][i]] for i in r['spans']['N']],0) for r in rows])
    for l in (12,28,32):
        yield 'hs'+str(l),floats(np.load(nat.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,3])
    t={l:dict(np.load(nat.D/f'main_{l}.npz')) for l in (28,30,31)}
    for j,l in zip('AB',[28,30]):
        z=floats(t[l]['head'])
        yield j,z[:,:128]
        yield j+'adj',z[:,128:]
    for col in ['gate','up','z']:
        for i,j in enumerate('CD'):yield j+col,floats(t[30+i][col][:,:1])
def contrast(x):
    y=x.reshape(-1,2,2,x.shape[-1]).astype(float)
    return y[:,:,0]-y[:,:,1]
def split(rows):
    families=np.array([x['family'] for x in rows[::4]])
    return {fam:np.flatnonzero(families==fam) for fam in sorted(set(families.tolist()))}
def methods():
    return {'heads':['A','B'],'adj':['Aadj','Badj'],'units':['Cz','Dz'],
            'all':['A','B','Cz','Dz'],'gate':['Cgate','Dgate'],'up':['Cup','Dup']}
@threadpool_limits.wrap(limits=4)
def run(q,s):
    rows=q['cases'];N=len(rows)//4;log=logger(D,1000);log('start',0,4)
    scores,y=arrays(rows);y=contrast(y)
    folds=split(rows);save(D/'folds.json',{k0:v.tolist() for k0,v in folds.items()})
    K={}
    for name,x in features(rows):
        v=contrast(x).reshape(N*2,-1)
        K[name]=v@v.T
    log('kernels',1,4)
    methods0={name:[name] for name in ['embedding','hs12','hs28','hs32','A','B','Cz','Dz']}
    methods0.update(methods());out={name:np.zeros_like(y) for name in methods0}
    for j,(fam,test) in enumerate(folds.items()):
        train=np.setdiff1d(np.arange(N),test)
        need(len(train)>=80,'training coverage')
        for order in [0,1]:
            t=train*2+(1-order);v=2*test+order
            ix=np.ix_(np.r_[t,v],t)
            for name,keys in methods0.items():
                M=sum(K[key][ix]/max(1e-12,np.mean(K[key].diagonal()[t])) for key in keys)/len(keys)
                fit=M[:len(t)]
                coef=np.linalg.solve(fit+.25*np.eye(len(t)),y[train,1-order])
                out[name][test,order]=M[len(t):]@coef
        if j%10==0:log('families',j+1,len(folds))
    np.savez(D/'predictions.npz',**out)
    log('forecast',3,4);save(D/'risk.json',risk(rows,scores,out['heads']));log('done',4,4)
def risk(rows,scores,head):
    obs=[v for v in lines(nat.D) if v['stage']=='main']
    use=[i for i,x in enumerate(rows) if x['panel']=='same' and obs[i]['strict'] and obs[i^1]['strict']]
    z=scores[:,:11];idx=np.arange(len(rows))
    new=z-np.repeat(head[:,:,:11].reshape(-1,11),2,0)*np.where(idx%2==0,1,-1)[:,None]
    def order(y):
        winner=np.argmax(z,1);x=y.copy();x[idx,winner]=-np.inf
        gap=y[idx,winner]-x.max(1)
        return [int(i) for i in sorted(use,key=lambda j:gap[j])[:len(use)//4]]
    return dict(eligible=use,head=order(new),baseline=order(z))
def assignment(rows,target):
    gold=np.array([r['gold'] for r in rows]).reshape(-1,2,2)
    tab=[v for v in lines(nat.D) if v['stage']=='main']
    choice=np.array([r['word'] if r['first']==r['word'] else -1 for r in tab]).reshape(-1,2,2)
    taxa=rows[::4];gg=np.array([r['genus'] for r in taxa])
    correct=(choice==gold).all(2);rev=(choice==gold[:,:,::-1]).all(2)
    results={}
    for label,take in [('diff',[r['panel']=='diff' for r in taxa]),
             ('new',[r['panel']=='diff' and r['unseen'] for r in taxa]),
             ('old',[r['panel']=='diff' and not r['unseen'] for r in taxa]),
             ('absent876',[r['panel']=='diff' and r['unseen876'] for r in taxa])]:
        mask=np.array(take)
        z=correct[mask];v=rev[mask]
        if not len(z):continue
        y=gg[mask];ids=np.unique(y,return_inverse=True)[1]
        signed=z.astype(int)-v.astype(int)
        directions=(target[mask]>0).astype(int)-(target[mask]<0).astype(int)
        def perm(a):
            totals=np.bincount(ids,weights=a.sum(1))
            flips=2*np.random.default_rng(4475).integers(2,size=(20000,len(totals)),dtype=np.int8)-1
            return float((1+sum(flips@totals>=totals.sum()))/20001)
        results[label]=dict(pairs=len(z),genera=len(set(y)),both=int(z.all(1).sum()),reverse_both=int(v.all(1).sum()),
            exact=z.sum(0).tolist(),reverse=v.sum(0).tolist(),adv=ci(signed.mean(1),y),p=perm(signed),
            positive=(target[mask]>0).sum(0).tolist(),negative=(target[mask]<0).sum(0).tolist(),
            direction=ci(directions.mean(1),y),score_p=perm(directions))
    return results
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];raw,y=arrays(rows);target=contrast(y)
    fx=np.load(D/'predictions.npz');need(read(D/'risk.json')==risk(rows,raw,fx['heads']),'risk')
    N=len(rows)//4
    genera=np.array([x['genus'] for x in rows[::4]])
    diff=np.array([x['panel']=='diff' for x in rows[::4]])
    separate=np.array([x['unseen'] for x in rows[::4]])
    labels=np.array([x['gold'] for x in rows]).reshape(N,2,2)
    def compare(g):
        return np.take_along_axis(g[:,:,:11],labels,axis=2)[:,:,0]-np.take_along_axis(g[:,:,:11],labels,axis=2)[:,:,1]
    out=dict(assignment=assignment(rows,compare(target)));stats=[];tab=[]
    for label,mask in [('diff',diff),('newdiff',diff&separate),('olddiff',diff&~separate),('same',~diff)]:
        if not mask.any():continue
        rep=out[label]={};errors={}
        truth=compare(target)[mask]
        rep['natural_direction']=float((truth>0).mean()) if label!='same' else None
        for name,x in fx.items():
            yhat=x[mask];d=target[mask]
            per=((yhat-d)**2).mean(axis=1)
            errors[name]=per[:,:11].sum(1)
            direction=compare(x)[mask]
            row=dict(group=label,method=name,pairs=int(mask.sum()),genera=len(set(genera[mask])),
                hue=float(1-errors[name].sum()/(d[:,:,:11]**2).sum()*2),
                z=float(1-per[:,11].sum()/(d[:,:,11]**2).sum()*2),
                direction=float((direction>0).mean()) if label!='same' else None,
                same_sign=float((direction*truth>0).mean()) if label!='same' else None)
            rep[name]=row;stats.append(row)
        rep['gain']={a:ci(errors[a]-errors['heads'],genera[mask]) for a in ['adj','embedding']}
        rep['passed']=bool(rep['heads']['genera']>=20 and rep['heads']['hue']>=.1 and all(
            rep['heads']['hue']-rep[t]['hue']>=.05 and lo[1]>0 for t,lo in rep['gain'].items()))
    for i in range(N):
        for j in range(2):
            a0,a1=rows[4*i+2*j:4*i+2*j+2]
            tab.append(dict(pair=a0['pair'],order=a0['order'],genus=a0['genus'],family=a0['family'],panel=a0['panel'],
                left=a0['noun'],right=a1['noun'],actual=target[i,j].tolist(),**{l:v[i,j].tolist() for l,v in fx.items()}))
    return out,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
