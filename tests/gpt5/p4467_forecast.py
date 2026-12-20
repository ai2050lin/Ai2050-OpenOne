"""Predict worst new species before applying either frozen P4466 address. No access to edited readouts."""
import p4467_shared as sh,p4467_trace as tr
from p4467_shared import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f,nat,interval)
from threadpoolctl import threadpool_limits
from scipy.linalg import cho_factor,cho_solve
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
FEATURES=['embedding','hs27_join','hs33_final','z34']
RULE=('Prospective F4 with access to clean unmodified activations only. Before evaluating old addresses '
 'on new inputs, predict B34 merged local L2 peak over eight same-field finals per species. '
 'Primary old aliases method 46 directions, 56 main, top 7. Preselect hs33 final ridge using antecedent '
 'raw coordinates. Approximate old address from eligible 384 old guard finals, four target and four '
 'sibling endpoints; no prefixes. Set ridge 1e-5 mean guard squared norm. Targets 1 others 0. '
 'Score by max abs on 8 same-field new natural prompts. No post-change data, no use of old candidate '
 'parameters or Z for early predictor. Baselines maximum cosine to 4 target queries on old template '
 'centered states, static noun mean with cosine and ridge, lexical, and family, genus. '
 'Pick no winners after evaluation. z34 same-site privileged, hs27 newline exploratory. '
 'Ties by symbol for ranks. Require hit rate >=80%, >=.10 higher than best of all static, metadata and '
 'hs33 cosine baselines, lower paired source family resampled bound >0 (4000 draws seed4467), '
 'and Spearman median across species >=.50. Report ties, exact peak value error and first 7 recall '
 'of all positions over protection threshold among same-field final rows. '
 'This is local spill prediction, not an estimate of model answer change. CPU 1200s 2GiB.')
def design():
    return sh.design(__file__,[HERE/'p4467_trace.py'],'P4467 在应用旧改动前用早层物名和部位状态预测最大干扰对象',
        'B34 之前的 hs33 能预报哪种未见物种会被旧双名称写入干扰最多。','在旧材料上拟合末位代理，预报新材料风险，与名称和余弦比较。',
        RULE,'forecast',dict(features=FEATURES))
def fields(name,q):
    if name=='embedding':
        return tr.embeds(q['cases'][128:],nat.D),tr.embeds(b.data()[0]['cases'],r.D)
    if name=='z34':
        with np.load(nat.D/'main_B34.npz') as f0:return f64(f0['product']),f64(u.source('B34','product'))
    l=int(name[2:4]);j=2 if name.endswith('join') else 3
    return f64(sh.field(l,nat.D,'main')[:,j]),f64(np.concatenate([sh.field(l,r.D,t)[:,j] for t in ['pilot','main']]))
def fit(old,s,existing):
    P=[i for i in s['guards'] if existing[i]['form']==0]
    need(len(P)==384,'guard rows')
    X=old[P];lam=float((X*X).sum(1).mean())*1e-5
    B=cho_solve(cho_factor(X@X.T+np.eye(len(X))*lam),X)
    keys=[]
    for ep in s['endpoints']:
        pos,neg=b.partitions(ep,'two')
        V=old[np.r_[pos,neg]]
        R=V-(V@X.T)@B
        H=V@R.T
        weight=np.linalg.solve(.5*(H+H.T)+np.eye(8)*lam,np.r_[np.ones(4),np.zeros(4)])
        keys.append(weight@R)
    return np.stack(keys)
@threadpool_limits.wrap(limits=5)
def compute(q,s):
    need(not (BASE/'risk/local').exists(),'exposure')
    log=sh.logger(D,1200);log('init',0,4)
    oldrows=b.data()[0]['cases']
    predictions={};keys={}
    for i,key in enumerate(FEATURES):
        H,O=fields(key,q)
        A=fit(O,s,oldrows)
        keys[key]=A
        predictions[key+'_ridge']=np.abs(A@H.T)
        C,E=tr.center(H,O)
        T=np.concatenate([b.partitions(ep,'two')[0] for ep in s['endpoints']])
        predictions[key+'_cos']=(tr.normalize(E[T])@tr.normalize(C).T).reshape(46,4,-1).max(1)
        log(key,i+1,4)
    np.savez(D/'keys.npz',**keys)
    np.savez(D/'forecasts.npz',**predictions)
def score(q,s,first):
    table=[];entries=[]
    plants=read(f.D/'panel.json')[8:]
    with np.load(D/'forecasts.npz') as fs:
        for label in fs.files:
            vals=fs[label]
            need(np.isfinite(vals).all() and vals.shape==(46,896),'alignment')
            for n,i in enumerate(s['endpoints']):
                M=vals[n].reshape(56,8,2)[:,:,i%2].max(1)
                rank=sorted(range(56),key=lambda j:(-M[j],plants[j]['case_id']))
                for order,j in enumerate(rank,1):
                    symbol=plants[j]['case_id']
                    table.append(dict(case_id=f'{label}_{i}_{symbol}',label=label,index=i,symbol=symbol,
                                      estimate=float(M[j]),rank=order))
                entries.append(dict(label=label,index=i,top7=','.join(plants[j]['case_id'] for j in rank[:7]),
                                    unique=len(np.unique(M))))
    return dict(scope='Forecast only, no outcomes.',count=len(table)),table,entries
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,sh.prior,False,2)
