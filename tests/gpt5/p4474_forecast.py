"""P4474. Hold out both test families. Select whole heads and native units without any colour score."""
import p4474_native as m
from p4474_native import (np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
   natural,make,threadpool_limits,delta,floats,check_write,parent,HUES,logger)
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='0efbd53d5c7b17b45acab4fee7fcb3e596e330e7f156596cae70841c28587def'
BUDGET={'A':8,'M':1024}
RULE=('After exact native decomposition. Exposed data, no blind claim. Hold out four-name dyad, both families and all '
 'touching dyads. Rank top 8 whole heads or top 1024 MLP units over B12..32 by signed mean projection toward '
 'other name species difference in hs33, compare equal scalar budget by mean squared change times column squared norm '
 'and fixed random. No logits in selection. Predict signed within-color within-format between-species contrasts: '
 '11 centered hue scores, winning color gap, B34/U9998 and its final knockout first-step damage. '
 'Linear kernel ridge, lambda=.25 mean training diagonal, no intercept, train common test scientific and reverse. '
 'Compare zero, token length, mean embedding, hs12/25/33 and other name observed target (privileged check). '
 'Main 8-head forecast must recover >=.10 squared error vs zero on centered hue and win by >=.05 over embedding, '
 'hs12 and energy, paired dyad lower>0; >=.10 for gap and damage separately. '
 'Held projection share of picked heads must exceed energy at positive lower bound and be >=.02 absolute. '
 'Fixed predictions paired bootstrap 4000 seed4474, overlapping training. Freeze nominations for matched causal test '
 'even if predictive rule fails, as separate mechanistic falsification. CPU 9GiB, disk 1GiB, 900s.')
def design():
    _,q,s=late.design()
    return make(__file__,'forecast','P4474 留科跨名预报同色个体分差、9998 和损伤',
      '跨名称投影选出的等预算连接能预测同色两个物体的分差。',
      '排除两科及牵连配对，训练与测试分属不同名称类型。',RULE,q,
      dict(ref=REF,ids=s['ids'],seed=4474,budget=BUDGET),['p4474_native.py'],False,list(range(35)),
      'Existing last-position native features, target-only original scores and U9998 knockout.')
def prior():
    need(file_sha(m.D/'index.json')==REF,'native')
    b.prior(m);m.prior()
def folds(rows):
    fam=np.array([x['family'] for x in rows]).reshape(40,4)
    return [np.flatnonzero(~np.isin(fam,x).any(1)) for x in fam]
def truth(q):
    pre,post,d,z=bias.arrays(q)
    raw=np.load(unit.D/'scores.npy')[:,[0,2]]
    gold=np.array([r['gold'] for r in q['cases']])
    margin=late.g.margins(raw,gold)[:,0]
    loss=(b.color(raw[:,1],q)!=gold)
    need(np.all(pre.argmax(1)==gold) and sum(loss)==63,'targets')
    return delta(np.column_stack((pre-pre.mean(1,keepdims=True),margin,z,loss)))
def embed(rows):
    table={}
    for d in k.p.PARENTS:
        fn=d/'embeddings.npz'
        need(read(d/'index.json')['files'][fn.name]==file_sha(fn),'embeddings')
        with np.load(fn) as f:table.update(zip(f['keys'],floats(f['vectors'])))
    return np.stack([np.mean([table[r['ids'][j]] for j in r['spans']['N']],0) for r in rows])
def native(j,ids):
    F=[];C=[];E=[]
    for l in LS:
        with np.load(m.D/f'{l}{j}.npz') as v:
            z=floats(v['x'][ids])*v['norm']
            x=delta(z).reshape(40,2,v['c'].shape[1],-1)
            F.append(x);C.append(v['c']);E.append(np.square(x).sum(3).mean(1))
    return np.concatenate(F,2),np.column_stack(C),np.column_stack(E)
def rank(j,c,e,tr):
    top=BUDGET[j];random=np.random.default_rng(4474).permutation(c.shape[1])[:top]
    def choose(x):return np.stack([np.argsort(-x[t].mean(0,dtype=float),kind='stable')[:top] for t in tr])
    return {j:choose(c),j+'Energy':choose(e),j+'Random':np.tile(random,(40,1))}
def predict(x,y,tr,cols=None):
    result=np.zeros_like(y)
    for i,t in enumerate(tr):
        X=(x if cols is None else x[:,:,cols[i],:]).reshape(40,2,-1).astype(float)
        for j in range(2):
            v=X[t,1-j];K=v@v.T
            lam=.25*np.trace(K)/len(t)
            result[i,j]=(X[i,j]@v.T)@np.linalg.solve(K+max(1e-10,lam)*np.eye(len(t)),y[t,1-j])
    return result
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('begin',0,9)
    rows=q['cases'];ids=s['ids'];tr=folds(rows);y=truth(q)
    save(D/'folds.json',[v.tolist() for v in tr])
    pred={'zero':y*0,'otherObserved':y[:,::-1],
          'length':predict(delta(np.array([len(v['ids']) for v in rows])),y,tr),
          'embed':predict(delta(embed(rows)),y,tr)}
    for i,l in enumerate([12,25,33]):
        pred['hs'+str(l)]=predict(delta(floats(natural(rows,l)[:,3])),y,tr)
        log('hs'+str(l),i+1,9)
    ix={};shares={}
    for j in BUDGET:
        x,c,e=native(j,ids)
        for label,pick in rank(j,c,e,tr).items():
            ix[label]=pick;shares[label]=np.take_along_axis(c,pick,axis=1).sum(1,dtype=float)
            pred[label]=predict(x,y,tr,pick)
            log(label,3+len(ix),9)
        del x,c,e
    np.savez(D/'index.npz',**ix);np.savez(D/'share.npz',**shares)
    np.savez(D/'forecasts.npz',**pred)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];y=truth(q);tab=[];stats=[]
    tr=folds(rows)
    need([x.tolist() for x in tr]==read(D/'folds.json') and min(map(len,tr))>=20,'isolation')
    fx=np.load(D/'forecasts.npz');sh=np.load(D/'share.npz');ix=np.load(D/'index.npz')
    report={'share':{l:ci(x) for l,x in sh.items()}}
    for key,sl in dict(hue=slice(0,11),gap=slice(11,12),u9998=slice(12,13),damage=slice(13,14)).items():
        errors={label:((x[:,:,sl]-y[:,:,sl])**2).sum(2) for label,x in fx.items()}
        rep=report[key]={}
        for label,err in errors.items():
            report[key][label]=float(1-err.sum()/errors['zero'].sum())
            stats.append(dict(target=key,method=label,recovery=rep[label],mse=float(err.mean()),
                common=float(1-err[:,0].sum()/errors['zero'][:,0].sum()),
                scientific=float(1-err[:,1].sum()/errors['zero'][:,1].sum())))
        rep['comparisons']={l:ci(errors[l]-errors['A']) for l in ['embed','hs12','AEnergy']}
        rep['pass']=bool(rep['A']>=.1 and (key!='hue' or all(rep['A']-rep[l]>=.05 and v[1]>0 for l,v in rep['comparisons'].items())))
    for name in BUDGET:
        report['share'][name+'Adv']=ci(sh[name]-sh[name+'Energy'])
        report['share'][name+'Pass']=bool(report['share'][name][0]>=.02 and report['share'][name+'Adv'][1]>0)
    for i in range(40):
        for j in range(2):
            tab.append(dict(pair=i,name=rows[4*i+j]['name'],a=rows[4*i+j]['noun'],b=rows[4*i+j+2]['noun'],
                actual=y[i,j].tolist(),heads=ix['A'][i].tolist(),**{l:x[i,j].tolist() for l,x in fx.items()}))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
