"""Single-example addressability of natural flower responses. Diagnostic on existing endpoints only."""
import p4474_rescue as r
from p4474_rescue import (f,m,np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
    natural,make,threadpool_limits,delta,floats,check_write,parent,HUES)
from p4467_shared import logger
ROOT=BASE/'address';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a0daf25f532a7b3fc387501599e894658ace1b0573c81ee7f4e7959ce959204d'
RULE=('After P4474 rescue. Diagnostic only. Is single name positive sufficient for addressing? No edits. '
 'Use 351 Nfit-family rows as background, 51 disjoint-name taxa within them for gate calibration. '
 'For each clean held species build one key from a single common flower query, versus two-name maximum '
 'as privileged alternative. Full cosine after global fit mean, and ridge sphering with .25 mean centered '
 'energy (training Gram). No row, name, color or location labels at scoring. Compare name average embedding, '
 'hs12,25,30,31,32,33,34,40, B30H5, B31 products, B34 products, U9998; hs33 normalized cosine primary. '
 'Choose single threshold as 95th percentile higher of per-calibration-target maximum forbidden similarity '
 'in fit bank; strict >. Apply to all 876. Require all available same-taxon flower questions and no other '
 'question (including fruits) hit, check both members of frozen 40 same-color dyads separately and jointly. '
 'Necessary but insufficient final test >=20/40 joint (one name) and >10 percentage-point gain over embedding '
 'and hs12 with positive paired lower. Include optimistic per-target threshold bound and counterexamples. '
 'Two-name success on additional forms separately. Reuse, no blind or arbitrary position claims. '
 'Check if passing both names at all prompts then assess prefix and novel controls before any parameter action. '
 'Secondary post-hoc rescue robustness on same subjects: remove white and winning logit, same genus vs other '
 'and drop-one-pair sensitivity. No gate changes. CPU 900s disk 1GiB RAM9GiB.')
def design():
    q=k.data();ids=read(r.D/'selection.json')['ids']
    return make(__file__,'address','P4474 只给一种物名时能否定位全部别名并保护其余颜色',
      '平均移除后，单题相似度能在两方向同时定位同色不同物体。',
      '只用训练科校准，冻结阈值，对照词嵌入、另一名称键、全体非目标最高分。',RULE,q,
      dict(ref=REF,ids=ids,seed=4474,lambda_ratio=.25),['p4474_native.py','p4474_forecast.py','p4474_rescue.py'],
      False,list(range(41)),'Saved natural states, last prompt diagnostics only. Existing rescaled rescue.')
def prior():
    need(file_sha(BASE/'verification.json')==REF,'root')
    for mod in [m,f,r]:
        rec=read(BASE/'verification.json')['stages'][mod.ROOT.name]
        need(rec['index']==file_sha(mod.D/'index.json') and read(mod.D/'index.json')['files']==src.inventory(mod.D),'source')
    m.prior()
def material(q,s):
    rows=q['cases'];_,own,_=k.identities(rows)
    fit=np.array([x['subset']=='fitFamily' for x in rows])
    alias=np.array([x['role']=='alias' and x['shared']==0 for x in rows])
    tr=np.where(fit&alias)[0];ts=np.where(~fit&alias)[0]
    dy=np.array(s['ids']).reshape(40,4)[:,1::2].flatten()
    allids=np.r_[tr,dy,np.setdiff1d(ts,dy)]
    need((fit.sum(),len(tr),len(ts))==(351,51,87) and np.array_equal(own[dy],s['ids'][::2]),'dyads')
    flower=np.array([x['field']=='flower' for x in rows])
    yes=(own[None,:]==own[allids,None])&flower
    need(yes.sum(1).min()>=2,'keys')
    return fit,own,allids,yes
def features(rows):
    yield 'embed',f.embed(rows)
    for l in [12,25,30,31,32,33,34,40]:
        yield 'hs'+str(l),floats(natural(rows,l)[:,3])
    yield 'B30H5',floats(np.load(m.D/'30A.npz')['x'][:,5*128:6*128])
    yield 'B31z',floats(np.load(m.D/'31M.npz')['x'])
    Z=late.alias.saved(rows)
    yield 'B34z',Z
    yield 'U9998',Z[:,9998,None]
def cosine(g):
    u=np.sqrt(np.maximum(g.diagonal(),0))
    return np.clip(g/np.maximum(1e-12,u[:,None]*u[None,:]),-1,1)
def kernels(x,fit):
    x=x.astype(float);x-=x[fit].mean(0)
    g=x@x.T;yield '',cosine(g)
    a=g[fit][:,fit]
    if x.shape[1]>1:
        reg=.25*np.trace(a)/len(a)
        yield 'W',cosine(g-g[:,fit]@np.linalg.solve(a+reg*np.eye(len(a)),g[fit]))
def robust(q,s):
    rows=[q['cases'][i] for i in s['ids']]
    genus=np.array([v['genus'] for v in rows]);same=genus==genus[np.arange(len(rows))^2]
    raw=np.load(r.D/'scores.npy')[:,:,:11].astype(float)
    mask=np.ones((len(rows),11),bool)
    gold=np.array([v['gold'] for v in rows])
    mask[np.arange(len(rows)),gold]=False;mask[:,HUES.index('white')]=False
    stats={}
    for name,keep in [('whole',np.ones_like(mask)),('noWhiteOrWinner',mask)]:
        dev=raw-raw[:,0:1]
        w=keep[:,None,:]
        err=np.sum(w*(dev-(dev*w).sum(2,keepdims=True)/w.sum(2,keepdims=True))**2,axis=2)
        for method in ['AM','A','M','energy']:
            for group,take in [('all',np.ones(len(rows),bool)),('genus',same),('other',~same),
                    ('white',gold==9),('nonwhite',gold!=9)]:
                mid,right,wrong=[err[take,r.ARMS.index(method+'_'+i)].reshape(-1,4).sum(1) for i in ['mid','alias','wrong']]
                jack=1-(right.sum()-right)/(mid.sum()-mid)
                stats['_'.join([method,name,group])]=dict(n=len(right),better=int(sum(right<mid)),
                    sign=int(sum(right<wrong)),R=float(1-right.sum()/mid.sum()),loo=[float(jack.min()),float(jack.max())])
    return stats
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,15)
    fit,own,ids,yes=material(q,s);out={}
    for step,(name,x) in enumerate(features(q['cases'])):
        for tag,g in kernels(x,fit):
            out[name+tag]=g[np.r_[own[ids],ids]]
        log(name,step+1,15)
    np.savez(D/'similarities.npz',**out)
    save(D/'robust.json',robust(q,s))
    log('robustness',15,15)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];fit,own,ids,yes=material(q,s)
    need(robust(q,s)==read(D/'robust.json'),'robust')
    report={};tab=[];stats=[];paired={}
    index=np.arange(len(ids));ts=index[51:];dy=index[51:131]
    other=(np.arange(len(rows))[None,:]!=own[ids][:,None])&(np.arange(len(rows))[None,:]!=ids[:,None])
    extra=other&yes
    sibling=(own[ids][:,None]==own)&~yes
    gold=np.array([v['gold'] for v in rows])
    same=(gold[own[ids]][:,None]==gold)&~yes
    nameType=np.array([v['name']=='common' for v in rows])
    need(nameType[own[ids[51:]]].all(),'held source')
    with np.load(D/'similarities.npz') as data:
        for key,score in data.items():
            common,latin=np.split(score,2)
            for label,x in [(key,common),(key+'-both',np.maximum(common,latin))]:
                need(np.isfinite(x).all(),'scores')
                low=np.where(yes,x,np.inf).min(1)
                cal=np.where(yes[:51]|~fit,-np.inf,x[:51]).max(1)
                cutoff=float(np.quantile(cal,.95,method='higher'))
                false=np.where(yes,-np.inf,x);high=false.max(1);falseId=false.argmax(1)
                right=(low>cutoff);spill=high>cutoff
                ok=right&~spill;possible=low>high
                alias=x[index,ids]>cutoff
                pair=ok[dy].reshape(-1,2).all(1);paired[label]=pair
                dual=possible[dy].reshape(-1,2).all(1)
                relevant=ts[extra[ts].any(1)]
                outOfFit=ts[sibling[ts].any(1)]
                v=dict(method=label,cutoff=cutoff,hit_alias=int(alias[ts].sum()),all_flower=int(right[ts].sum()),
                    spill=int(spill[ts].sum()),same_color=int(((x>cutoff)&same)[ts].any(1).sum()),
                    sibling=int(((x>cutoff)&sibling)[ts].any(1).sum()),n_sibling=len(outOfFit),
                    correct=int(ok[ts].sum()),possible=int(possible[ts].sum()),
                    extra=len(relevant),extra_ok=int(ok[relevant].sum()),paired=int(pair.sum()),bound=int(dual.sum()))
                stats.append(v);report[label]=v
                for i in ts:
                    j=int(falseId[i])
                    tab.append(dict(method=label,anchor=int(own[ids[i]]),alias=int(ids[i]),noun=rows[own[ids[i]]]['noun'],
                        alt=rows[ids[i]]['noun'],weakest=float(low[i]),score=float(x[i,ids[i]]),highest=float(high[i]),
                        competitor=j,wrong=rows[j]['noun'],field=rows[j]['field'],correct=bool(ok[i]),possible=bool(possible[i])))
    comp={k0:ci(paired['hs33'].astype(float)-paired[k0]) for k0 in ['embed','hs12']}
    report['comparison']=comp
    report['passed']=bool(paired['hs33'].sum()>=20 and all(t[0]>.1 and t[1]>0 for t in comp.values()))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
