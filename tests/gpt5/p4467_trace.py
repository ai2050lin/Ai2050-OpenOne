"""Cross-name joint matching. Labels are used for retrospective splits only."""
from threadpoolctl import threadpool_limits
import p4467_shared as sh
from p4467_shared import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f,nat,interval)
ROOT=BASE/'trace';PF=ROOT/'preflight.json';D=ROOT/'local'
FEATURES=['embedding','hs27_join','hs33_final','z34','unit9998']
RULE=('Before reserve outcomes P4467-natural prespecified hs27 join and hs33 final. '
 'Use 56 main only, 896 queries. Each query matches among 56x2 candidates in opposite name, '
 'order and frame. Center each name x order x frame on its mean over 128 P4464 objects and BOTH fields, '
 'never condition scores on query part or true color. Cosine raw dimensions. Ties fail. '
 'Static mean of actual noun tokens has no part, compare its known-field retrieval as conservative baseline. '
 'Also compare B34 full product and absolute scalar distance for U9998. Primary joint target unique first '
 'among all 112. For both named checkpoints require >=.50 joint, gain >=.10 vs static given-field '
 'and 95% lower above zero (4000 paired family draws seed4467). Report fixed-field sibling-species '
 'same-genus comparisons against main and 128 old objects, difference after no shared noun IDs, '
 'opposite part same species, part-only, joint retrieval vs correct colors. Stage discovery only. '
 'Single-actor untrained cosine, CPUBLAS FP64 1200s 2GiB. No effect or probability claim.')
def design():
    return sh.design(__file__,[],'P4467 物名与部位同时翻转表达时的联合寻址逐层轨迹',
        '已选 hs27 换行与 hs33 末位能在换名、换序、换句式时保留同一物种和部位。','原始维度中心化余弦，模板均值来自既有 128 种。',RULE,'trace',dict(features=FEATURES))
def embeds(rows,folder):
    with np.load(folder/'embeddings.npz') as f:
        E=dict(zip(f['keys'],f64(f['vectors'])))
    return np.stack([np.mean([E[x['ids'][j]] for j in x['spans']['N']],axis=0) for x in rows])
def positions(j):
    return np.array([x for i in range(56) for x in (i*16+2*j,i*16+2*j+1)])
def normalize(mat):
    return mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-16)
def center(raw,old):
    P=old.reshape(128,8,2,-1).mean(axis=(0,2))
    return [(v.reshape(-1,8,2,v.shape[1])-P[None,:,None,:]).reshape(v.shape) for v in (raw,old)]
def matrices(raw,old,unit=False):
    x,y=center(raw,old)
    rows=[]
    for j in range(8):
        A=x[positions(j)]
        ind=(np.arange(128)[:,None]*16+2*(j^7)+np.arange(2)).ravel()
        B=np.vstack([x[positions(j^7)],y[ind]])
        if unit:s=-abs(A[:,0,None]-B[None,:,0])
        else:s=normalize(A)@normalize(B).T
        rows.append(s)
    out=np.empty((896,368))
    for j,matrix in enumerate(rows):out[positions(j)]=matrix
    return out
@threadpool_limits.wrap(limits=6)
def compute(q,s):
    log=sh.logger(D,1200)
    log('enter',0,43)
    rows=q['cases'][128:]
    src=b.data()[0]['cases']
    F={'embedding':matrices(embeds(rows,nat.D),embeds(src,r.D))}
    modes=['join','final']
    for l in range(41):
        old=np.concatenate([sh.field(l,r.D,t)[:,2:] for t in ['pilot','main']])
        test=sh.field(l,nat.D,'main')[:,2:]
        for slot,tag in enumerate(modes):
            F[f'hs{l:02d}_'+tag]=matrices(f64(test[:,slot]),f64(old[:,slot]))
        if l%5==0:log('hidden',l+1,43)
    with np.load(nat.D/'main_B34.npz') as f0:
        raw=f64(f0['product'])
    former=f64(u.source('B34','product'))
    F['z34']=matrices(raw,former)
    F['unit9998']=matrices(raw[:,[9998]],former[:,[9998]],True)
    np.savez(D/'cosines.npz',**F)
    log('finish',43,43)
def masks(q):
    rows=q['cases'][128:]
    ca=rows+b.data()[0]['cases']
    ids=np.arange(896)
    gold=2*(ids//16)+ids%2
    goals=ids^14
    for i,g in enumerate(goals):
        x,y=rows[i],rows[g]
        need(all(x[k]!=y[k] for k in ('name','form','order')) and x['symbol']==y['symbol'] and
             x['field']==y['field'],'alignment')
    col=np.arange(368)[None,:]
    field=(col%2==gold[:,None]%2)
    genre=np.equal.outer([x['genus'] for x in rows],[x['genus'] for x in ca[::16]]).repeat(2,axis=1)
    gen=genre&field&(col!=gold[:,None])
    need(gen.any(1).all(),'congener')
    clean=np.array([not ({x['ids'][j] for j in x['spans']['N']}&
                     {rows[g]['ids'][j] for j in rows[g]['spans']['N']}) for x,g in zip(rows,goals)])
    return dict(rows=rows,ids=ids,target=gold,goal=goals,gen=gen,clean=clean,
        given=(col!=gold[:,None])&field&(col<112),field=field,
        wrong=(col<112)&(col!=gold[:,None]),families=[x['family'] for x in rows])
def assess(M,I):
    ids=I['ids'];y=I['target'];val=M[ids,y]
    def peak(mask):return np.max(np.where(mask,M,-np.inf),axis=1)
    gap=val-peak(I['wrong'])
    best=peak(I['field']&(np.arange(368)<112))
    anti=peak(~I['field']&(np.arange(368)<112))
    return dict(joint=gap>0,same_part_species=val>peak(I['given']),genus=val>peak(I['gen']),
        sibling=val>M[ids,y^1],part=best>anti,rank=1+(I['wrong']&(M>=val[:,None])).sum(1),
        gap=gap,value=val,best=M[:,:112].argmax(1))
def score(q,s,first):
    I=masks(q)
    with (nat.D/'cases.csv').open(encoding='utf-8-sig') as stream:
        behavior=list(csv.DictReader(stream))[128:]
    good=np.array([x['match']==x['first_match']=='True' for x in behavior])
    good2=good&good[I['goal']]
    groups=[];rows=[];primary={}
    with np.load(D/'cosines.npz') as data:
        baseline=assess(data['embedding'],I)['same_part_species']
        for name in data.files:
            M=data[name]
            need(np.isfinite(M).all(),'finite')
            v=assess(M,I)
            ok=v['joint']
            clean=I['clean']
            g=dict(label=name,total=len(ok),joint=int(ok.sum()),objects=int(ok.reshape(-1,16).all(1).sum()),
                same_part_species=int(v['same_part_species'].sum()),genus=int(v['genus'].sum()),
                sibling=int(v['sibling'].sum()),part=int(v['part'].sum()),clean_n=int(clean.sum()),
                clean_joint=int(ok[clean].sum()),clean_given=int(v['same_part_species'][clean].sum()),
                clean_genus=int(v['genus'][clean].sum()),median_rank=float(np.median(v['rank'])),
                median_gap=float(np.median(v['gap'])),natural_n=int(good2.sum()),natural_joint=int(ok[good2].sum()),
                target_wrong=int((ok&~good).sum()))
            groups.append(g)
            if name not in FEATURES:continue
            stats=interval(ok.astype(float)-baseline,I['families'])
            primary[name]=dict(**g,improvement=stats,passed=bool(stats['mean']>=.1 and stats['lo']>0 and ok.mean()>=.5))
            for i,x in enumerate(I['rows']):
                idx=16*int(v['best'][i]//2)+((i^14)&14)+int(v['best'][i]%2)
                rows.append(dict(case_id=name+'_'+x['case_id'],feature=name,query=x['case_id'],index=i,
                    goal=I['rows'][I['goal'][i]]['case_id'],family=x['family'],best_first=I['rows'][idx]['case_id'],
                    disjoint=bool(clean[i]),correct=bool(good[i]),both_correct=bool(good2[i]),
                    **{k:z[i].item() for k,z in v.items()}))
    return dict(primary=primary,passed=all(primary[key]['passed'] for key in FEATURES[1:3]),
                scope='Cosine matching, not a parameter edit.'),rows,groups
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,sh.prior,False,2)
