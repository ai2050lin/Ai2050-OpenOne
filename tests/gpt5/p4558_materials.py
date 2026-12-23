"""Frozen paired donor mapping plus independent item counts and USDA third-name crosschecks."""
from p4558_base import *
from itertools import combinations
SRC53=BASE/'p4553'
THIRD='36a1fbb2a1c711622ef16797233845838b9e521af3be34e35a0bb1fecbe5d5fb'
def old53():
    require(sha(SRC53/'final.json')==THIRD,'53')
    for k in ['material','natural']:
        d=SRC53/k/'local';p=read(d/'index.json')
        require(sha(d/'index.json')==read(SRC53/'final.json')['success'][k]and p['files']==files(d) and p['plan']==sha(d.parent/'offline_plan.json'),k)
    return read(SRC53/'material/local/roster.json')['bank'],np.load(SRC53/'natural/local/field.npz')['alone'].reshape(-1,3,2,15)
def matched(mat):
    rows=frames();sub=mat['subjects']
    def span(i,j):
        r=rows[4*i+j];return r['ids'][r['pos'][4]:r['pos'][6]]
    groups=defaultdict(list)
    for j,s in enumerate(sub):groups[s['genus'],len(span(j,0)),len(span(j,1))].append(j)
    pairs=[]
    for ids in groups.values():
        for i,j in combinations(ids,2):
            a,b=sub[i],sub[j]
            require(a['part']==b['part']and a['family']==b['family'],'family')
            clear=not (set(span(i,0)+span(j,0))&set(span(i,1)+span(j,1)))
            plain=clear and not ((tri(a['names'][0])|tri(b['names'][0]))&(tri(a['names'][1])|tri(b['names'][1])))
            pairs.append(dict(ids=[i,j],part=a['part'],family=a['family'],genus=a['genus'],same=a['gold']==b['gold'],
                code=[a['code'],b['code']],plain=plain))
    return pairs
def run(d,store):
    mat=doc();sub=mat['subjects'];bank,s=old53();pairs=matched(mat)
    require(len(pairs)==396,'frozen N')
    top=classify(s[...,:11])
    gold=np.array([v['gold']for v in bank])
    seen={s['family']for s in sub};lookup={v['code']:j for j,v in enumerate(sub)}
    for j,r in enumerate(bank):
        if r['code'] in lookup:
            a=sub[lookup[r['code']]]
            require(a['names']==r['names'][::2]and a['gold']==int(gold[j]),'common')
    accurate=top==gold[:,None,None]
    owners=[];reports=[]
    for j,r in enumerate(bank):
        owners.append(dict(code=r['code'],family=r['family'],genus=r['genus'],newFamily=r['family']not in seen,
            ownerSeen=r['code']in lookup,changed=not r['retained'],gold=r['gold'],correct=accurate[j].sum(),all=bool(accurate[j].all())))
    for tag,mask in [('all',np.ones(len(bank),bool)),('newFamily',np.array([v['newFamily']for v in owners])),
        ('changed',np.array([v['changed']for v in owners])),('owners',np.array([v['ownerSeen']for v in owners]))]:
        for k,sl in [('currentCommon',[0,2]),('historicCommon',[1,2]),('three',[0,1,2])]:
            eligible=np.flatnonzero(mask);ok=accurate[:,sl,:].all((1,2))
            same=diff=sa=da=0
            for i,j in combinations(eligible,2):
                if bank[i]['genus']!=bank[j]['genus']:continue
                hit=int(ok[i]and ok[j])
                if gold[i]==gold[j]:same+=1;sa+=hit
                else:diff+=1;da+=hit
            reports.append(dict(group=tag,forms=k,n=len(eligible),correct=int(ok[mask].sum()),same=same,sameHit=sa,diff=diff,diffHit=da))
    for k,rr in [('scope',reports),('owners',owners)]:check41(d,k+'.csv',rr,store)
    if store:save(d/'pairs.json',pairs)
    else:require(pairs==read(d/'pairs.json'),'pairs')
    print(len(pairs),Counter((v['part'],v['same'],v['plain'])for v in pairs),flush=True)
if __name__=='__main__':
    spec=dict(SPEC,history=THIRD,question="Relative id crossover. All 396 comparable unordered congeners in released 346 records, equal token count between plants in both registers; same-color primary, no cross-register trigram/token subset. Additional 3-name USDA P4553 natural result calibration for correct prompts and new-family candidates, no answer filtering in matched. Use older prompts as calibration only, re-pair among distinct owners within genus. No blind claims.")
    calc(protocol('materials',spec,['materials']),run)
