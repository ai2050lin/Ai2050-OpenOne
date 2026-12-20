"""Partitioned native coordinate evidence. No intervention scores used for row-wise selection."""
from scipy.special import softmax
import p4470_heads as h
from p4470_heads import (np,BASE,need,read,save,src,execute,HERE,file_sha,b,g,f64,threadpool_limits)
ROOT=BASE/'rank';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='98afd6562821a290f6a8cbcccb6a8c7744953a2ccbb3129f98f4581a147ec0c8'
RULE=('After observing marginal layer and head screen, use ONLY train families to rank coordinates. '
 'At B34 rank normalized X_j by mean covariance without centering of w_up[j]*deltaX[j] with delta up '
 'from base to full, and B28 in selected G1 to natural. Also rank V inputs and output directions '
 'for train-selected single B28/H6 by projection on scalar direct path w_up W_O[h] sum a_n delta V_n; '
 'use unaltered query and attention over all valid tokens incl self, noun contributions only. No estimate '
 'of the intervening blocks. Check saved BF16 vs float64 raw matrix recompute relative RMS <1%. '
 'Budgets 1,8,32,128,512, all and baselines largest absolute weight, RMS input and deterministic random. '
 'Evaluate sum of components, no refit. Descriptive stability gate on held-out families: top32 recovers '
 'at least half projection and relative error below 0.7 for B34 full and layer path, plus best baseline '
 'error advantage 0.05. Otherwise retain as diagnostic only. No GPU. 4GiB, CPU 600s.')
def design():
    _,q,orig=h.design()
    s=dict(folds=orig['folds'],source=REF,layer=28,head=6)
    return h.make(__file__,['p4470_cuda.py'],'P4470 从 B28 第6头沿值和输出权重到第9998单元的原生坐标分解',
        '少量固定输入坐标可在不同科上恢复上投影的变化。',RULE,'rank',q,s,False)
def prior():
    need(file_sha(h.D/'index.json')==REF,'heads')
    b.prior(h)
    sel=read(h.D/'conclusion.json')['selection']
    need(sel['layer']['index']==28 and sel['head']['index']==6,'screen')
def load(n):return np.load(h.D/(n+'.npy'),mmap_mode='r')
def run(q,s):save(D/'receipt.json',dict(source=REF))
def rms(y):return float(np.sqrt((y*y).mean()))
def err(x,y):return rms(x-y)/rms(y)
def proj(x,y):return float((x*y).sum()/(y*y).sum())
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    groups,y,t=h.dataset(q,s)
    I=groups['train'];J=groups['test']
    report={};tab=[];sc=[];rank={}
    def assess(name,dx,w,dy):
        contributions=dx*w
        raw=contributions.sum(1)
        r=err(raw,dy)
        report[name]=dict(or_error=r)
        cov=contributions[I].T@dy[I]
        def order(v):return np.argsort(-v,kind='stable')
        orders=dict(product=order(cov),weight=order(abs(w)),vary=order((dx[I]**2).mean(0)),random=np.random.default_rng(4470).permutation(len(w)))
        rank[name]={k:v.tolist() for k,v in orders.items()}
        test={}
        for key,ids in orders.items():
            for budget in sorted(set(min(len(w),k) for k in [1,8,32,128,512,len(w)])):
                prediction=contributions[:,ids[:budget]].sum(1)
                T=dict(name=name,method=key,n=budget,dev=proj(prediction[I],dy[I]),beta=proj(prediction[J],dy[J]),
                   rel=err(prediction[J],dy[J]),individual=int(((prediction[J]*dy[J])>0).sum()))
                sc.append(T)
                if budget==32:test[key]=T
        top=orders['product'][:32]
        report[name].update(top=top[:8].tolist(),hold=test['product']['beta'],err=test['product']['rel'],
            advantage=min(test[k]['rel'] for k in ('weight','vary','random'))-test['product']['rel'])
        for j in range(len(q['cases'])):
            tab.append(dict(case_id=q['cases'][j]['case_id'],pair=j//8,fold=s['folds'][j//8],arm=name,
                     measured=float(dy[j]),linear=float(raw[j]),top32=float(contributions[j,top].sum())))
    X=load('X');up=f64(load('up'));W=f64(np.load(h.D/'unit.npz')['up'])
    j=list(h.ARM).index('layer28')
    inp=f64(X[:,0]);errx=max(err(f64(X[:,k])@W,up[:,k]) for k in (0,1,j))
    assess('full_up',f64(X[:,1])-inp,W,up[:,1]-up[:,0])
    assess('layer_up',f64(X[:,j])-inp,W,up[:,j]-up[:,0])
    vfile=np.load(h.D/'w28.npz')
    V=f64(vfile['V']);O=f64(vfile['O'])[:,128:256]
    x=f64(load('28_noun_input'));v=f64(load('28_noun_v'))
    Q=f64(load('28_q'))[:,1];K=f64(load('28_k'));values=f64(load('28_v'))
    noun=load('noun')
    need(np.array_equal(values[noun],v),'name values')
    valid=np.arange(64)[None,:]>=64-np.array([len(z['ids']) for z in q['cases']])[:,None]
    attention=softmax(np.where(valid,np.einsum('nh,nph->np',Q,K)/np.sqrt(128),-np.inf),1)
    heads=np.einsum('np,nph->nh',attention,values)
    ev=err(x@V.T,v);eh=err(heads,f64(load('28_out'))[:,128:256])
    need(max(errx,ev,eh)<.01,'precision')
    i=np.where(noun)[0]
    token=np.zeros_like(noun,dtype=int);token[noun]=np.arange(len(i))
    mate=token[np.arange(len(noun))^1][noun]
    need(np.array_equal(mate[mate],np.arange(len(i))),'token pairing')
    def diff(X):
        delta=np.zeros((len(Q),X.shape[1]))
        np.add.at(delta,i,(X[mate]-X)*attention[noun,None])
        return delta
    vn=diff(v);xn=diff(x)
    r=O.T@W
    direct=vn@r
    assess('value_axis',vn,r,direct)
    assess('value_input',xn,V.T@r,direct)
    report.update(precision=dict(up=errx,V=ev,head=eh),direct_vs_layer=dict(
        beta=proj(direct[J],(up[:,j]-up[:,0])[J]),error=err(direct[J],(up[:,j]-up[:,0])[J])))
    report['gate']=all(report[k]['hold']>=.5 and report[k]['err']<.7 and report[k]['advantage']>=.05 for k in ['full_up','layer_up'])
    if first:save(D/'rank.json',rank)
    need(read(D/'rank.json')==rank,'ranks')
    return report,tab,sc
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,2)
