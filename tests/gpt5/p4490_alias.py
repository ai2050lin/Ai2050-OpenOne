"""Name-only kernels without true partners at test. Two-way retrieval and held-family color effect."""
from p4490_base import *
ROOT=BASE/'alias';D=ROOT/'local';PF=ROOT/'preflight.json'
CONTROL=['spell','embed','V','mlp']
CAND='pieces_clean'
def prior():prior90()
def design():
    return plan90(__file__,'alias','从整段物名的词片关系预测异名对应与干预颜色响应',
       '在看见部位前，减去开发集词形能预测的部分后，物名词片跨层关系可区分异名和同色近邻。',
       '单条名称独立构造核，属内双向配对仅用于打分，并在所有 170 个候选中双向检索。再分科留出预测两头换 V 的单题效应。',
       'P4489 exposed, no search. Per name equal kernels for mean hs15 and mean of RMS inputs B28 B30 plus '
       'mean MLP V contributions and last-minus-mean of those three B28, B30, MLP signals. Center each on '
       '188 dev names then row normalize. Primary pieces_clean = equal seven-kernel average residualized '
       'by ridge .25 on dev features, equal trigram, token-count and length kernels. Secondary raw, end, '
       'mlp, V and lexical. No mate or genus at query. Within-genus 2x2 sum of cosines (double centering '
       'cannot change assignment), forced 170 alternatives each direction strict top-1, reciprocal and hard '
       'negative. Both frames paired >=.75 with gain >=.10 over spelling, embed, V and MLP lower>0, '
       'mutual >=.50. Own prefix old to rewrite and stable 21 diagnostic. Functional gate LOFO on other '
       'old families by part: kernel ridge .25, fixed dev feature map, train intercept and train-centered '
       'inputs. Predict centered natural minus V-only. Single and double R>.10 and gain>=.05 lower>0 '
       'vs controls and zero in both forms. 4000 family bootstrap seed4475 conditional. CPU 900s 72MiB.',
       dict(controls=CONTROL,primary=CAND,ridge=.25))
def run(q,s):save(D/'source.json',dict(grid=digest(q),span=rank.PAR,assay=upstream.PAR))
def unit_kernel(z):
    u=pair.unit(z-z[:188].mean(0))
    return u@u.T
def cosine_gram(K):
    d=np.sqrt(np.maximum(np.diag(K),1e-16))
    return K/d[:,None]/d[None,:]
def covariates(rows):
    ids=[np.array(r['ids'])[r['spans']['N']] for r in rows]
    lengths=np.array([len(z) for z in ids])
    _,keys=np.unique(np.concatenate(ids),return_inverse=True)
    t=np.zeros((868,max(keys)+1));np.add.at(t,(np.repeat(np.arange(868),lengths),keys),1.)
    return dict(spell=unit_kernel(al.oldp.words(rows)),token=unit_kernel(t),length=unit_kernel(np.eye(11)[lengths]))
def purify(K,P):
    x=K-P@K[:188]
    return cosine_gram(x-x[:,:188]@P.T)
def matrices(q):
    (keep,ix,si,tok),rows=contract(q)
    n=np.bincount(si);last=n.cumsum()-1
    need(np.array_equal(si[last],np.arange(len(rows))),'last')
    def agg(z):
        x=np.zeros((868,z.shape[1]));np.add.at(x,si,z)
        x/=n[:,None]
        return x,z[last]-x
    data=covariates(rows)
    lex=(data['spell']+data['token']+data['length'])/3
    P=np.linalg.solve(lex[:188,:188]+.25*np.eye(188),lex[:188]).T
    data['embed']=unit_kernel(al.oldp.forecast.vectors(getgrid())[keep])
    data['mean15']=unit_kernel(np.load(rec.D/'mean15.npy').reshape(868,-1).astype(float))
    raw=[];m=[]
    for l in HEAD:
        z=np.load(span.D/f'b{l}.npz')
        u,v=agg(f64(z['x']))
        data['input'+str(l)]=unit_kernel(u);data['context'+str(l)]=unit_kernel(v)
        raw.append(f64(z['raw']));m.append(z['pieces'][2::2].astype(float).sum(0))
    x=np.concatenate(m,1)
    data['V']=unit_kernel(agg(np.concatenate(raw,1))[0])
    u,v=agg(x)
    data['mlp']=unit_kernel(u);data['contextM']=unit_kernel(v);data['lastM']=unit_kernel(x[last])
    data['mlp_clean']=purify(data['mlp'],P)
    data['pieces']=sum(data[k] for k in ['mean15','input28','input30','mlp','context28','context30','contextM'])/7
    data[CAND]=purify(data['pieces'],P)
    return data,rows
def score2(K):
    S=K[::2,1::2]
    n=np.arange(170);m=n^1
    # Compare assignments only after all similarities have been frozen.
    pos=S[n,n]
    gap=(pos+pos[m]-S[n,m]-S[m,n])[::2]
    hit=np.where(abs(gap)<1e-12,.5,(gap>0).astype(float))
    scores=[];rivals=[]
    for q0 in [S,S.T]:
        r=q0.copy();np.fill_diagonal(r,-np.inf)
        rivals.append(r.argmax(1))
        scores.append(pos>r.max(1)+1e-12)
    ok=scores[0]&scores[1]
    return dict(gap=gap,hit=hit,forward=scores[0],reverse=scores[1],mutual=ok,
                impostor=rivals[0],back=rivals[1],pairwin=ok.reshape(85,2).all(1))
def lofo(K,f,y):
    # One model per part, both forms in test group, no held query supplies a fitting feature.
    z=K[188:,188:];out=np.empty_like(y)
    t=np.repeat(f,4)
    for fam0 in np.unique(f):
        train=np.flatnonzero(t!=fam0);test=np.flatnonzero(np.tile(t,2)==fam0)
        need(len(train)>0 and not np.any(np.isin(train,test)),'fold')
        h=z[:,train].mean(1)
        r=z-h[:,None]-h[None,:]+h[train].mean()
        G=cosine_gram(r)
        obs=y[train];mu=obs.mean(0)
        pred=np.linalg.solve(G[np.ix_(train,train)]+.25*np.eye(len(train)),obs-mu)
        out[test]=mu+G[np.ix_(test,train)]@pred
    return out
def as_rows(x):return x.reshape(-1,2,4,11).transpose(0,2,1,3).reshape(-1,22)
def as_cases(x):return x.reshape(-1,4,2,11).transpose(0,2,1,3).reshape(-1,11)
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('read',0,5);data,rows=matrices(q)
    log('map',1,5)
    X=center(np.load(effect.D/'scores.npy'))
    y=X[:,0]-X[:,2];f=fam(q)
    old=read(identity.D/'conclusion.json')
    stable=np.array([x['stable'] for x in lines(identity.D)[:85]],bool)
    need(stable.sum()==21 and np.array_equal(y,as_cases(as_rows(y))),'shape')
    yy=as_rows(y)
    preds={k:as_cases(lofo(K,f,yy)) for k,K in data.items()}
    log('held family',2,5)
    table=[];summary=[];out={};arr=dict(pred=np.stack(list(preds.values())),methods=np.array(list(preds)))
    for i,frame in enumerate(FRAMES):
        sl=paired_rows(i);r=rows[sl];ix=slice(i*HOLD,(i+1)*HOLD)
        res={k:score2(K[sl,sl]) for k,K in data.items()}
        hit={k:w['hit'] for k,w in res.items()}
        target=y[ix];guess=preds[CAND][ix]
        entry=out[frame]={}
        for k,details in res.items():
            row=entry[k]={}
            h0=details['hit']
            row.update(n=float(h0.sum()),stable=float(h0[stable].sum()),rate=ratio(h0,np.ones(85),f),
                  gains={v:ratio(h0-hit[v],np.ones(85),f) for v in CONTROL})
            for tag in ['forward','reverse','mutual','pairwin']:row[tag]=int(details[tag].sum())
            row['paired_gate']=bool(row['rate'][0]>=.75 and all(g[0]>=.1 and g[1]>0 for g in row['gains'].values()))
            if k in CONTROL:need(row['n']==old[frame]['match'][k]['correct'] and
                                row['mutual']==old[frame]['match'][k]['mutual'],'baseline '+k)
            row['functional']=stats(target,preds[k][ix],target*0,f)
            summary.append(dict(frame=frame,method=k,n=row['n'],stable=row['stable'],mutual=row['mutual'],
                    forward=row['forward'],reverse=row['reverse'],pairs=row['pairwin'],
                    single=row['functional']['record']['R'][0],interaction=row['functional']['interaction']['R'][0]))
            arr[frame+'_'+k]=data[k][sl,sl][::2,1::2]
        cmp=entry[CAND]['compared']={v:stats(target,guess,preds[v][ix],f) for v in CONTROL}
        main=entry[CAND]
        main['located']=bool(main['paired_gate'] and main['mutual']>=85)
        main['predicts']=bool(all(e['passed'] for w in [*cmp.values(),main['functional']] for e in w.values()))
        for j,item in enumerate(r[::2]):
            z=res[CAND];g=j//2
            table.append(dict(frame=frame,family=item['family'],genus=item['genus'],taxon=item['taxon'],common=r[2*j+1]['noun'],
                 stable=int(stable[g]),gap=float(z['gap'][g]),correct=float(z['hit'][g]),mutual=int(z['mutual'][j]),
                 forward=int(z['forward'][j]),reverse=int(z['reverse'][j]),
                 nearest_other_common=r[2*z['impostor'][j]+1]['noun'],nearest_other_taxon=r[2*z['back'][j]]['noun']))
        log(frame,3+i,5)
    if first:np.savez(D/'scores.npz',**arr)
    with np.load(D/'scores.npz') as a:need(all(np.array_equal(a[k],v) for k,v in arr.items()),'archive')
    log('done',5,5)
    return out,table,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
