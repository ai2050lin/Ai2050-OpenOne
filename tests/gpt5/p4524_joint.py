"""Post hoc diagnostics on the fixed new aliases: shared stems vs endpoints, evidence beyond color priors."""
from p4524_spill import *

def shuffled24(sub,y,w,group):
    groups=defaultdict(list)
    for i in np.flatnonzero(sub):groups[group[i]].append(i)
    draws=np.zeros(4097);rng=np.random.default_rng(4524)
    varying=0;count=0
    for ids in groups.values():
        if len(set(y[ids]))<2:continue
        n=len(ids);perm=np.vstack([np.arange(n),rng.random((4096,n)).argsort(1)])
        draws+=(w[ids]==y[ids][perm]).sum(1)
        varying+=1;count+=n
    if not count:return dict(groups=0,n=0)
    return dict(groups=varying,n=count,right=int(draws[0]),expected=float(draws[1:].mean()),p=float((draws>=draws[0]).sum()/len(draws)))

def joint24(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    refs,probes,owner=selections24()
    P=np.load(E24/'local/panel.npz')
    w=P['observed'];y=P['gold'];modes=masks24(refs)
    modes.update(onlyLast=modes['sameLast']&~modes['sameEpithet'])
    terminal=P['terminal'][:,0].astype(bool)
    epithet=np.equal.outer([v['synonym'].split()[1]for v in refs],[v['taxon'].split()[1]for v in items])
    idx=np.arange(len(y))
    for a,b0 in [(terminal,'sameLast'),(epithet,'sameEpithet')]:need(np.array_equal(a[idx,owner],modes[b0]),b0)
    groups=dict(family=[v['family']for v in refs],genus=[(v['family'],v['genus'])for v in refs])
    strict=np.where(w[:,0]==w[:,1],w[:,0],-1);good=strict==y
    data=np.load(D24/'scores.npy').reshape(-1,2,16)
    def raw24(k):
        return tok.decode([int(k[11])]) if k[13]>k[14] else '[tie]'
    cases=[dict(taxon=v['taxon'],alias=v['synonym'],ending=int(terminal[j].sum()),epithet=int(epithet[j].sum()),
                sameLast=bool(modes['sameLast'][j]),sameWord=bool(modes['sameEpithet'][j]),NP=raw24(data[j,0]),PN=raw24(data[j,1]),both=bool(good[j])) for j,v in enumerate(refs)]
    log('catalog',1,3)
    result={};summary=[]
    for scope in ['all','disjoint','sameEpithet','onlyLast','differentLast','rare','strict']:
        mask=modes[scope]
        stats={k:shuffled24(mask,y,strict,v)for k,v in groups.items()}
        stats.update(n=int(mask.sum()),both=int((good&mask).sum()))
        result[scope]=stats
        for k in ['name12','answer34','chars','tokens']:
            model=P[k];hit,rank,t,other=trial24(model,owner)
            l0=mask&terminal[idx,owner]&(terminal.sum(1)>1)
            e0=mask&epithet[idx,owner]&(epithet.sum(1)>1)
            tin=trial24(np.where(terminal[:,None,:],model,-np.inf),owner)[0]
            ein=trial24(np.where(epithet[:,None,:],model,-np.inf),owner)[0]
            summary.append(dict(scope=scope,model=k,n=int(mask.sum()),rank=int((hit&mask).sum()),
                rankAndCorrect=int((hit&mask&good).sum()),terminalCandidates=int(l0.sum()),winEnd=int((l0&tin).sum()),
                epithetCandidates=int(e0.sum()),winEpithet=int((e0&ein).sum())))
    log('within-family and genus',2,3)
    # Class imbalance diagnostic: stage-specific actual top outputs, unique hit computed from token sets.
    per={}
    for k in range(11):
        mask=y==k
        if not mask.any():continue
        per[inv.HUES[k]]=dict(n=int(mask.sum()),both=int((good&mask).sum()),predict=int((strict==k).sum()))
    log('colors',3,3)
    return dict(perColor=per,shuffle=result,limit='Post hoc. Within heterogeneous groups only, compare both forms correct to 4096 permutations of the existing labels. Conditional randomization tests score alignment, not causal storage. Multiple comparisons not confirmation.'),cases,summary

if __name__=='__main__':
    stage24(J24,joint24,'Diagnostic after terminal association. Separate shared species epithet from ID-only match. Restrict to gallery rivals sharing the same terminal token or epithet. Permute color labels inside variable families and genera on the 480, without singleton credit. Preserve both unique top answers and ties.',[G24,E24],['p4524_extension.py','p4524_identity.py','p4524_spill.py'])
