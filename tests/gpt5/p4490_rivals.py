"""Post hoc exact decomposition of two-way name collisions. No new forward pass."""
from p4490_base import *
import p4490_units as units,p4490_alias as alias
ROOT=BASE/'rivals';D=ROOT/'local';PF=ROOT/'preflight.json'
A='be384388c6866034dbc736c23e6921ae8881ad31cf26b7bc867b0b50518870dc'
METHODS=['V','mlp','spell','pieces_clean','shared','energy','z5','z20','x5','up5']
def prior():
    need(file_sha(BASE/'audit.json')==A,'parent')
    for m in (alias,units):
        checkmod(m,read(BASE/'audit.json')['stages'][m.ROOT.name]['index'])
    checkmod(identity,read(previous.BASE/'audit.json')['stages']['identity']['index'])
def design():
    return plan90(__file__,'rivals','区分同属冲突、跨属冲突和二选一强制配对产生的表观成功',
        '若主要卡在属的选择，即使必须双向互为第一，只保留同属候选也应救回大多数跨名称定位失败。',
        '使用已冻结的相似矩阵，禁止改分。逐个物种区分同属和跨属竞争，分别统计两问法同时通过的比例，另报原本答对的两物种。',
        'Post hoc diagnostic P4490. No new fit. Each 170 by 170 score matrix: strict reciprocal best '
        'in each frame vs one other in genus and vs 168 others separately, ties within 1e-12 lost. '
        'Across both exposed frames classify any in-genus failure and any out-of-genus failure. Rescue '
        'requires global failure but both frames locally reciprocal. Primary V and early z5 require '
        'rescue >.5 of failed species with family bootstrap lower>.5. Report proportions conditional '
        'on fixed rival list, jointly true 21 genera and whole pairs, assignment without individual winners, '
        'exact token and >=4-letter shared word overlap. Secondary same-genus matched comparison vs spelling. '
        'No tuning, no independent tests. 4000 family samples seed4475. CPU 900s, 72MiB.',
        dict(prev=A,features=METHODS),['p4490_alias.py','p4490_units.py','p4490_relay.py','p4490_precision.py','p4490_verify.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=A))
def metrics(x):
    i=np.arange(170);j=i^1
    def scores(a):
        w=a.copy();w[i,i]=w[i,j]=-np.inf
        return a[i,i]-a[i,j],a[i,i]-w.max(1)
    near,far=scores(x);n2,f2=scores(x.T)
    d=near[::2]+near[1::2]
    return np.minimum(near,n2),np.minimum(far,f2),d
def masks(rows):
    def tokens(x):return {x['ids'][j] for j in x['spans']['N']}
    def words(x):return {w for w in x['noun'].casefold().replace('-',' ').split() if len(w)>=4}
    def shared(fn):return np.array([bool(fn(x)&fn(y)) for x,y in zip(rows[::2],rows[1::2])])
    return shared(tokens),shared(words)
def inputs(k):
    path=alias.D/'scores.npz' if k in alias.CONTROL+[alias.CAND] else units.D/'results.npz'
    with np.load(path) as a:return [a[f+'_'+k] for f in FRAMES]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('start',0,10);_,rows=contract(q)
    f=fam(q);r=rows[paired_rows(0)];token,word=masks(r)
    ok=np.array([v['stable'] for v in lines(identity.D)[:85]],bool)
    stable=np.repeat(ok,2);need(stable.sum()==42,'known')
    main={};tab=[];summary=[];hits={}
    for step,k in enumerate(METHODS):
        cache=inputs(k)
        near,far,delta=[np.stack(v) for v in zip(*map(metrics,cache))]
        local=(near>1e-12).all(0);other=(far>1e-12).all(0);both=local&other;hits[k]=both
        assigned=(delta>1e-12).all(0)
        def pairwin(v):return v.reshape(85,2).all(1)
        need(not (pairwin(local)&~assigned).any(),'forced')
        def count(mask):
            return dict(total=int(mask.sum()),mutual=int((both&mask).sum()),in_only=int((~local&other&mask).sum()),
                out_only=int((local&~other&mask).sum()),both_rivals=int((~local&~other&mask).sum()),
                local=int((local&mask).sum()),outside=int((other&mask).sum()))
        def fraction(a,b0):return ratio(a.reshape(85,2).sum(1),b0.reshape(85,2).sum(1),f)
        rescue=fraction(local&~other,~both)
        obj=main[k]=dict(all=count(np.ones(170,bool)),stable=count(stable),no_shared_token=count(~token),
            no_shared_word=count(~word),assigned=int(assigned.sum()),pair_local=int(pairwin(local).sum()),
            pair_all=int(pairwin(both).sum()),pair_stable=int((pairwin(both)&ok).sum()),
            rescue=rescue,passed=bool(rescue[0]>.5 and rescue[1]>.5))
        summary.append(dict(method=k,**obj['all'],assigned=obj['assigned'],pair_local=obj['pair_local'],
                            pair_all=obj['pair_all'],stable=obj['stable']['mutual'],pair_stable=obj['pair_stable'],
                            rescue=rescue[0],low=rescue[1],high=rescue[2]))
        for j,x in enumerate(r[::2]):
            tab.append(dict(method=k,taxon=x['taxon'],common=r[2*j+1]['noun'],genus=x['genus'],family=x['family'],
                        stable=int(stable[j]),token=int(token[j]),word=int(word[j]),in1=float(near[0,j]),in2=float(near[1,j]),
                        out1=float(far[0,j]),out2=float(far[1,j]),assigned=int(assigned[j//2]),
                        local=int(local[j]),outside=int(other[j]),hit=int(both[j])))
        log(k,step+1,10)
    for k,v in hits.items():
        main[k]['vs_spelling']=ratio((v.astype(float)-hits['spell']).reshape(85,2).sum(1),np.ones(85)*2,f)
        main[k]['beyond_spelling']=int((v&~hits['spell']).sum())
    return main,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
