"""P4559 supplement: independently recompute native/centered multiway matches, list stable owners and sham rescues."""
from p4559_base import *
from p4549_solo import group49,meta49
FINAL='478420b69c693024a9c1bb9444f019c18423ffdba8a54d2a8b706cc19a3527b4'
def run(d,store):
    bank=read(D/'roster/local/bank.json');s=bank['subjects'];r=bank['rows']
    a=[v for v in s if v['source']>=0];codes=np.array([v['code']for v in a]);q=field('readout','pairs');I=q['idx']
    m=field('identity','lookup');pool=m['chance']>0;strict=pool&m['strict']
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-12)
    groups=np.array([v['genus']+'|'+str(v['gold'])for v in a])
    lookup={};checks=0
    for l in [0,8,12,16,20]:
        arr=np.load(D/'retest/local'/('names'+str(l)+'.npy'),mmap_mode='r')
        for j,k in enumerate(['F','E']if l else ['B']):
            key=k+str(l)
            v=unit(arr[I,j].astype(float));y=np.zeros((len(a),2,2,2))
            for group in np.unique(groups[pool]):
                ix=np.flatnonzero(groups==group)
                for b in (0,1):
                    h=v[ix] if not b else unit(v[ix]-v[ix].mean(0,keepdims=True))
                    for f in [0,1]:
                        for nm in [0,1]:
                            z=h[:,nm,f]@h[:,1-nm,1-f].T
                            gap=z-z.diagonal()[:,None]
                            y[ix,b,f,nm]=(gap.max(1)<1.e-7)/(np.abs(gap)<1.e-7).sum(1)
                            checks+=len(ix)
            require(np.array_equal(y,m[key+'top']),'projection '+key)
            lookup[key]=(y==1).all((2,3))
    def across(k,layers):
        return np.stack([lookup[k+str(l)]for l in layers]).all(0)
    F=across('F',[8,12,16,20]);E=across('E',[8,12,16,20]);B=lookup['B0']
    mid=across('F',[8,12,16])
    gold=np.array([v['gold']for v in a])[:,None,None,None]
    top=q['top'][I];ok=(top==gold);nat=ok[...,0];lost=nat&~ok[...,1]
    v=field('retest')['score'][I,...,:11].astype(float)
    err=(v-v[...,0:1,:]).var(-1).mean((1,2))
    def values(x):return x.sum((1,2))
    both=values(lost&ok[...,9]&ok[...,10])
    only=values(lost&ok[...,9]&~ok[...,10]);wrong=values(lost&~ok[...,9]&ok[...,10])
    effects=[];members=[]
    for sample,mask in [('all',pool),('strict',strict),('equalStrict',strict&q['equal'])]:
        ids=np.flatnonzero(mask);items=[a[i]for i in ids];agg=group49(items) if meta49(items)['families']>=5 else None
        for u,mode in enumerate(['native','centered']):
            hit=mask&F[:,u];n=np.flatnonzero(hit)
            sums=[int(x[n].sum())for x in [values(lost),both,only,wrong]]
            row=dict(sample=sample,unit=mode,**meta49(items),stable=len(n),mid=int(mid[ids,u].sum()),early=int(E[ids,u].sum()),base=int(B[ids,u].sum()),
                stableNoBase=int((hit&~B[:,u]).sum()),Fperfect=int(nat[n].all((1,2)).sum()),lost=sums[0],both=sums[1],onlyAlias=sums[2],onlySham=sums[3],
                neither=sums[0]-sum(sums[1:]),aliasG='',wrongG='')
            if len(n)and err[n,1].sum()>0:
                row.update(aliasG=1-err[n,9].sum()/err[n,1].sum(),wrongG=1-err[n,10].sum()/err[n,1].sum())
            effects.append(add(row,agg,dict(rate=F[ids,u],vsE=F[ids,u]*1.-E[ids,u],vsB=F[ids,u]*1.-B[ids,u]),{}))
    for j in np.flatnonzero(pool):
        h=a[j];wrongCodes=[s[r[r[k]['sham']]['owner']]['code']for k in I[j,:,0]]
        members.append(dict(code=h['code'],family=h['family'],taxon=h['names'][0],alias=h['names'][1],gold=h['gold'],candidates=int(round(1/m['chance'][j])),
            strict=bool(strict[j]),equal=bool(q['equal'][j]),native=bool(F[j,0]),centered=bool(F[j,1]),base=bool(B[j,1]),cut=bool(E[j,1]),
            allCorrect=bool(nat[j].all()),lost=values(lost)[j],both=both[j],onlyAlias=only[j],onlySham=wrong[j],sham=wrongCodes,
            answers=top[j].reshape(4,-1).T.tolist()))
    check41(d,'summary.csv',effects,store);check41(d,'members.csv',members,store)
    pack(d,'checks.npz',dict(checks=np.array(checks),F=F,E=E,B=B,strict=strict,pool=pool),store)
    print('multiway checks',checks)
if __name__=='__main__':
    require(sha(D/'final.json')==FINAL,'final')
    h=read(D/'final.json')
    for k,v in h['success'].items():require(verify(k)==v,k)
    require(all(sha(HERE/f)==v for f,v in h['code'].items()),'main')
    spec=dict(SPEC,parentFinal=FINAL,scope='Post-result descriptive supplement. Recompute multiway from vectors with different algebra. A stable match requires unique correct in each direction and each opposite prefix at every hs8/12/16/20. External within-set centering versus native. Count rescue ties when F right E wrong. Conditional stable subset selected, tiny, no population claim. Alias/sham G unweighted owner only, no individual contrast.')
    p=protocol('stable',spec,[],['identity','readout','retest']);p['code']['verify_p4559.py']=sha(Path(__file__))
    calc(p,run)
    print('supplement',verify('stable'))
