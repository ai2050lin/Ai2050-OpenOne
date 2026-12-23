"""Post hoc identity comparison and counterfactual energy accounting, no outcome fitting."""
from p4556_identification import *
from p4556_early import KEYS
def run(d,store):
    doc=data();sub=doc['subjects'];pairs=doc['pairs']
    groups=np.array([v['genus']for v in sub]);idx=np.array([p['ids']for p in pairs])
    f=field('replay');v=field('focus');st=f['stats'].reshape(-1,4,4).astype(float).mean(1)
    nr=f['removed'].transpose(0,2,1).reshape(-1,4,5).astype(float).mean(1)
    require(np.array_equal(nr[:,0],nr[:,1]+nr[:,2])and np.array_equal(nr[:,0],nr[:,3]+nr[:,4]),'partitions')
    summary=[];retrieval=[];energy=[];examples=[];data2={}
    for g,i,agg in sets(sub):
        a,m,b,total=st[i].T
        energy.append(add(dict(**g),agg,dict(zip(['all','intra','across','near','far'],nr[i].T)),
            dict(A=(a,b),M=(m,b),interaction=(b-a-m,b),disturb=(b,total))))
    chosen={v['code']for v in p55.table('candidates','candidates')}
    masks=list(sets(pairs));E=field('identify','metrics')
    for pool,name in enumerate(['mean','end','stem']):
        cache={};rep={}
        for k,key in enumerate(KEYS+['focus']):
            raw=f['gram16'][k,pool]if key!='focus'else v['gram16'][0,pool]
            geo,ranks,chance=calculate(raw.astype(float),f['edges'],idx,groups)
            obs=geo[:,[0,1],[0,1]]
            cache[key]=score49(obs).mean(1);rep[key]=ranks
            if name=='mean':
                data2[key]=geo
                for i,q in enumerate(sub):
                    if q['code']not in chosen|{'CAHY4'}:continue
                    p=np.flatnonzero((idx==i).any(1))
                    examples.append(dict(code=q['code'],arm=key,paired=float(cache[key][p].mean()),worst=float(obs[p].min()),
                        raw=float(ranks[i,0].mean()),center=float(ranks[i,1].mean())))
        for key,score in cache.items():
            for g,i,agg in masks:
                summary.append(add(dict(**g,arm=key,pool=name),agg,
                    dict(match=score[i],vsF=(score-cache['F'])[i],vsFirst=(score-cache['first'])[i],
                         intraVsAcross=(cache['intraWord']-cache['acrossWord'])[i],
                         nearVsFar=(cache['adjacent']-cache['far'])[i],mVsA=(cache['keepMLP']-cache['keepAttention'])[i],
                         zeroOneVs23=(cache['pair01']-cache['pair23'])[i]),{}))
            ids=np.flatnonzero(chance>0)
            for g,j,agg in sets([sub[q]for q in ids]):
                for k,how in enumerate(['raw','centered']):
                    i=ids[j];val=rep[key][i,k].mean((1,2))
                    retrieval.append(add(dict(**g,pool=name,method=how,arm=key),agg,dict(hit=val,vsF=val-rep['F'][i,k].mean((1,2)),vsChance=val-chance[i]),{}))
    for key,arr in [('matched',summary),('retrieval',retrieval),('cost',energy),('cases',examples)]:check41(d,key+'.csv',arr,store)
    pack(d,'cos.npz',data2,store)
if __name__=='__main__':
    calc(protocol('pieces',dict(SPEC,failed=sha(D/'split/local/index.json'),fix='Transpose removed from batch x mask x row to batch x row x mask before aggregation; keep partitions check.',comparison="Use hs16, old and extra separately, same binary and opposite-prefix multiway metrics as main. Natural focus replication two new prompts. Compare near/far, within/between words, frozen attention/MLP difference. Norms are actual hs8 realized increments. Only binary and retrieval, no hue claims from early study."),['early','internal','identification','split','pieces'],['internal','replay','focus','identify']),run)
