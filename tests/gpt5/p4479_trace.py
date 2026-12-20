"""P4479: distinguish a name, its alternate name, and the plant organ in the exposed fields."""
import p4478_control as ctl
from p4478_control import (sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,linear_sum_assignment)
from scipy.special import expit
from scipy.optimize import minimize
BASE=LAST.parent/'p4479';ROOT=BASE/'trace';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='b4ca67c639329c070a4457d5635345156bc32bdee3e48d7e0c3f62e2374e6f2e'
RULE=('All historical data exposed. New question: Does changing part add name-link information beyond unchanged '
 'noun, word form, hs32WD, family, order? All 340 scientific names plus 64 absent from common-name gallery. '
 'All 41 endpoints for raw similarity; hidden state at noun end and answer. Compare 5 folds by family hash, '
 'train logistic on identities of remaining families only, no held family labels/columns or output color. '
 'Unsupervised centering/whitening transductive, 340 gallery, compare mean over opposite orders. Add chr2-4, '
 'token means, hs32WD, hs[28,30,32,34] averaged noun and terminal WD, same-layer flower minus fruit, B28/H6, '
 'B30/H5 and neighbors. Single-column assignment vs 1:1, no answer or position. Main multi vs old hs32WD '
 '>=.05 top1 gain and lower >0, gains on clean and same, >=.5 top1 and >=.25 same both-name-pairs; 4000 '
 'family bootstrap seed 4475. Distinguish false acceptance absent, confidence via min top margin 90th pct '
 'of all nonmatches on training aliases with true candidate omitted. No open-world claims. '
 'Separate organ: P4476 flower-fruit centroid hs28 with original midpoint vs unlabelled pilot terminal mean '
 'at sentence and field. No cut search. Paired secondary. CPU 3 threads 1500s disk 1GiB.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(0,),boundary='Natural'):
    scripts=['p4478_lock.py','p4478_fresh.py','p4478_transfer.py','p4478_threshold.py','p4478_sentence.py','p4478_control.py',
        'p4479_trace.py']+list(extra)
    plan,_,_=fit.make(entry,tag,title,hyp,method,rule,q,s,scripts,gpu,layers,boundary)
    plan['dataset'].update(id='p4479-'+tag,exposure='P4478 subjects, templates and baseline outputs exposed. Explanatory. No new biological labels.')
    plan['analysis']['method_version']='p4479-'+tag+'-v1'
    plan.update(objective='区分同色花的跨名识别、部位选取及 B34 第 9998 单元对颜色读出的影响。',
       alternatives='共用词形、科属先验、问句格式、位置、均值漂移、通用颜色读出。')
    validate_plan(plan);return plan,q,s
def dataset(m):
    q=read(m.D/'questions.json')
    return dict(q,cases=[u for u in q['cases'] if u['stage']=='main'])
def design():
    q=dataset(fresh);s=dict(seed=4475,audit=REF,sentence=digest(dataset(sent)),old=digest(p.data()),pilot=file_sha(sent.D/'pilot_hs28.npy'))
    return make(__file__,'trace','P4479 从物名末到答题末位，按科留出诊断错配和果题误触',
        '花果条件响应能帮助区分同属物种，少量无标签同句校准有助于分开部位。',
        '旧场全层轨迹，加上不含测试科的配对学习，分开给定候选、未入库和问句漂移。',RULE,q,s,
        [],False,list(range(41)),'Stored BF16 noun and terminal. No forward.')
def prior():
    need(file_sha(LAST/'verification.json')==REF,'audit')
    for mod in [fresh,sent,n,lock,ctl]:b.prior(mod)
def fold(f):return int(digest(['4479',f])[:10],16)%5
def rows0(q):
    rows=q['cases']
    a=rows[:1360]+rows[2720:2976];c=rows[1360:2720]+rows[2976:3232]
    ix=np.r_[:1360,2720:2976];jx=np.r_[1360:2720,2976:3232]
    need(len(a)==len(c)==1616 and all(u['taxon']==v['taxon'] and u['field']=='flower' and v['field']=='fruit'
         and u['noun']==v['noun'] and u['order']==v['order'] for u,v in zip(a,c,strict=True)),'order')
    need([x['taxon'] for x in a[:1360:4]]==read(lock.D/'names.json'),'old names')
    return a,ix,jx
def pack(v):return v.reshape(404,4,-1).transpose(1,0,2)
def similarity(v,wd=False):
    # Gallery transform never uses common names of the 64 absent queries.
    u=pack(v);a=u[:2];c=u[[3,2],:340]
    a=r.unit(a-a.mean(1,keepdims=True));c=r.unit(c-c.mean(1,keepdims=True))
    if wd:a,c=r.decor(a),r.decor(c)
    S=a@c.transpose(0,2,1)
    if wd:S=r.density(S)
    return S.mean(0)
def clean(a):
    return np.repeat(r.ident.info(p.data())[2],2)
def lexical(a):
    e=np.load(fresh.D/'embeddings.npz')
    table=dict(zip(e['keys'],f64(e['vectors'])))
    tok=np.stack([np.mean([table[u['ids'][j]] for j in u['spans']['N']],0) for u in a])
    grams=[r.ident.chars(v) for v in a];words={k:i for i,k in enumerate(sorted(set.union(*grams)))}
    X=np.zeros((len(a),len(words)))
    for i,g in enumerate(grams):X[i,[words[k] for k in g]]=1
    return dict(embedding=similarity(tok),spell=similarity(X))
def margin(S):
    pair=np.partition(S,-2,axis=1)[:,-2:]
    return pair[:,1]-pair[:,0]
def model(M,train):
    ii=np.flatnonzero(train)
    X=M[ii][:,ii];y=np.eye(len(ii),dtype=float)
    mu=X.mean((0,1));sd=np.maximum(X.std((0,1)),1.e-9)
    X=((X-mu)/sd).reshape(-1,len(sd))
    X=np.column_stack((X,np.ones(len(X))))
    target=y.ravel()
    def func(w):
        z=X@w
        return (np.logaddexp(0,z)-target*z).sum()+.5*w@w,X.T@(expit(z)-target)+w
    res=minimize(func,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=700,ftol=1e-11))
    need(res.success,'logistic')
    w=res.x;S=((M-mu)/sd)@w[:-1]+w[-1]
    # Distribution of null margins on other-family training gallery, correct name removed.
    null=S[ii][:,ii];np.fill_diagonal(null,-np.inf)
    return S,np.quantile(margin(null),.90),np.array([*w])
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1500);log('start',0,46)
    a,ix,jx=rows0(q);S=lexical(a);traj=[];features=[]
    labels=np.array([fold(v['family']) for v in a[::4]])
    for l in range(41):
        x=np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        need(np.array_equal(x[ix[::2],0],x[jx[::2],0]),'causal invariance')
        for key,j in [('noun',0),('last',3)]:
            u,v=f64(x[ix,j]),f64(x[jx,j])
            sim=similarity(u);pos=np.arange(340);winner=sim[:340].argmax(1)
            diff=sim[:340,pos][pos,pos]-sim[pos,pos^1]
            gap=np.linalg.norm(pack(u-v),axis=-1).mean(1)
            traj.append([l,j,(winner==pos).sum(),(diff>0).sum(),*gap.tolist()])
            if l in [28,30,32,34]:
                S[key+str(l)]=similarity((u+v)*.5,True)
                if j==3:S['contrast'+str(l)]=similarity(u-v,True)
                if l==32 and j==3:S['freshWD']=similarity(u,True)
        log('state',l+1,46)
    for l in [28,30]:
        h=f64(np.load(fresh.D/f'main_{l}.npz')['head'])
        for j,branch in enumerate(['head','neighbor']):
            z=h[:,j*128:(j+1)*128]
            S[branch+str(l)]=similarity((z[ix]+z[jx])*.5,True)
            S[branch+'Contrast'+str(l)]=similarity(z[ix]-z[jx],True)
    ui=S['freshWD'];prior=np.load(n.D/'retrieval.npz')['hs32WD'].mean(0)
    np.save(D/'trajectory.npy',traj);np.savez(D/'features.npz',**S)
    names=list(S)
    simple=['embedding','spell','freshWD'];both=simple+[k for k in names if k.startswith(('noun','last'))]
    full=both+[k for k in names if k.startswith(('head','contrast'))]
    sets=dict(simple=simple,levels=both,multi=full,nohead=both+[k for k in names if k.startswith('contrast')],
        neighbor=both+[k for k in names if k.startswith(('neighbor','contrast'))])
    save(D/'columns.json',sets)
    vals={k:np.zeros((404,340)) for k in sets};threshold={};weights={}
    for k,keys in sets.items():
        M=np.stack([S[i] for i in keys],2)
        cutoff=np.empty(404);ws=[]
        for z in range(5):
            train=labels[:340]!=z;test=labels==z
            score,t,w=model(M,train);vals[k][test]=score[test];cutoff[test]=t;ws.append(w)
        threshold[k]=cutoff;weights[k]=np.stack(ws)
        log(k,41+len(weights),46)
    np.savez(D/'scores.npz',**vals);np.savez(D/'cuts.npz',**threshold);np.savez(D/'weights.npz',**weights)
    side=np.load(lock.D/'part.npz');organ={}
    for tag,mod in [('field',fresh),('sentence',sent)]:
        def get(part):
            v=f64(np.load(mod.D/f'{part}_hs28.npy',mmap_mode='r')[:,-1])
            return v@side['w']-side['offset']
        raw=get('main');pilot=get('pilot')
        organ[tag]=np.c_[raw,raw-pilot.mean()+.5]
    np.savez(D/'organ.npz',**organ)
def hits(S):
    i=np.arange(340);return (S[:340]>=S[i,i,None]).sum(1)==1
def counts(hit,m):
    pair=m.reshape(-1,2).all(1)
    return dict(n=int(m.sum()),top=int(hit[m].sum()),pairs=int(pair.sum()),both=int(hit.reshape(-1,2).all(1)[pair].sum()))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a,ix,jx=rows0(q);rows=a[::4];fams=np.array([v['family'] for v in rows[:340]])
    same=np.array([v['panel']=='same' for v in rows[:340]])
    allm=same|~same;old=np.load(n.D/'retrieval.npz')['hs32WD'].mean(0)
    other=dict(np.load(D/'scores.npz'));T=dict(np.load(D/'cuts.npz'))
    S=dict(np.load(D/'features.npz'));M=dict(old=old,**S,**other)
    I=np.arange(340);orig=hits(old);flags=clean(a);output={};stats=[];tab=[]
    for k,y in M.items():
        hit=hits(y);pred=y.argmax(1);gap=margin(y)
        v=output[k]={}
        for group,m in dict(all=allm,same=same,clean=flags,diff=~same).items():
            delta=ci((hit.astype(float)-orig)[m],fams[m])
            z=counts(hit,m)
            info=dict(method=k,group=group,**z,sibling=int((pred[:340]==(I^1))[m].sum()),
                vsold=delta[0],low=delta[1],high=delta[2])
            v[group]=info;stats.append(info)
        if k in other:
            accepted=gap>T[k]
            v['reject']=dict(novel=int(accepted[340:].sum()),accepted=int(accepted[:340].sum()),correct=int((accepted[:340]&hit).sum()))
            # Secondary batch diagnostic; score scales of different folds may differ.
            j=np.random.default_rng(4479).permutation(340)
            ai,pick=linear_sum_assignment(y[:340,j],maximize=True);assign=j[pick]
            v['assign']=counts(assign==I,allm);v['assign_same']=counts(assign==I,same)
        for i,u in enumerate(rows[:len(y)]):
            tab.append(dict(method=k,taxon=u['taxon'],family=u['family'],fold=fold(u['family']),target=i if i<340 else None,
                 choice=int(pred[i]),candidate=rows[pred[i]]['taxon'],margin=float(gap[i]),unique=bool(gap[i]>0),
                 accepted=bool(accepted[i]) if k in other else None))
    for tag,mod in [('field',fresh),('sentence',sent)]:
        organ=np.load(D/'organ.npz')[tag];yr=np.array([v['field']=='flower' for v in dataset(mod)['cases']])
        report={}
        for i,key in enumerate(['original','pilot']):
            call=organ[:,i]>=.50
            report[key]=dict(n=len(yr),missed=int((~call&yr).sum()),false=int((call&~yr).sum()),correct=int((call==yr).sum()))
        output[tag]=report
    x=output['multi'];output['pass']=bool(x['all']['top']>=170 and x['all']['vsold']>=.05 and x['all']['low']>0
        and x['same']['both']>=22 and min(x[g]['vsold'] for g in ['same','clean'])>0)
    return output,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
