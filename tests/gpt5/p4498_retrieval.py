"""Remove lexical kernel predictions before matching. No true cross-name ID used as a predictor."""
from p4498_base import *
import p4498_signed as sg
ROOT=BASE/'retrieval';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='c60e9ffe20ce3040f0a96ed8340ee2575bf29942a2e90af572cec52d7fcdf175'
def prior():prior98();checkmod(sg,PAR)
def design():
    return plan98(__file__,'retrieval','剔除名称表面线索后，B11 能否从 170 个名字中识别并保护同色近邻',
      '即使词形和词嵌入可预报的部分去掉后，整段有符号乘积仍能在全体异名检索中胜过后层基线，并区分同属同花色。',
      '冻结 P4486 词形核，另加词嵌入作更严对照。按科排除，两个名称类型分别拟合。只用名称，不用花果答案。',
      'Exposed. Primary residual from lexical kernel and embedding cosine half each. Raw and lexical '
      'only also reported. For each frame and name form remove unit-feature prediction by other-family '
      'ridge .25 with intercept. Compare signed mean product and down to absolute, lexical, embedding, '
      'P4488 aligned hs15 mean and raw. 170 candidates each way, strict top1, true labels only to score. '
      'Require .25 top1 per direction and gain .05 lower>0 over spelling, embedding, hs15, absolute, '
      'both wordings. Report all four strict wins per species and both members. Separately require '
      'same-color dyad .65 and gain>=.05 lower>0 over controls and >=.50 strict. Report no overlap, '
      'matched length, 21 known flower and spell-mispredicted strata. Check assignment separately using '
      'sum for both possible pairings, no pairing as predictor. No implicit claim of perfect lexical '
      'removal. 4000 family draws seed4475 CPU 900s 72MiB.',
      dict(signed=PAR,ridge=.25),['p4498_signed.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),signed=PAR))
def residual_weights(q,k):
    a=np.arange(680);f=np.tile(fam(q).repeat(4),2)
    out=np.zeros_like(k)
    for part in np.unique(f):
        for group in range(4):
            use=(a//340)*2+(a%2)==group
            train=np.flatnonzero(use&(f!=part));test=np.flatnonzero(use&(f==part))
            M=k[np.ix_(train,train)];B=k[np.ix_(test,train)]
            mu=M.mean(0);g=mu.mean()
            C=M-mu[None]-mu[:,None]+g
            b=B-mu[None]-B.mean(1)[:,None]+g
            w=np.linalg.solve(C+.25*np.eye(len(C)),b.T).T
            out[np.ix_(test,train)]=w+(1-w.sum(1)[:,None])/len(C)
    need(np.max(abs(out.sum(1)-1))<1e-9 and (out[f[:,None]==f[None,:]]==0).all(),'fold')
    return np.eye(680)-out
def geometry(q):
    z,L=bank98(q);u=unit0(z['embed'])
    A=residual_weights(q,L)
    B=residual_weights(q,(L+u@u.T)/2)
    yield 'lex',L
    for key,x in sg.vectors(q):
        if key.endswith('End'):continue
        v=unit0(x) if key=='spell' else normframe(x,q)
        yield key,v@v.T
        if key in ('spell','embed'):continue
        for tag,H in [('Lex',A),('Both',B)]:
            vv=unit0(H@unit0(x))
            yield key+tag,vv@vv.T
    x=np.load(rec.D/'mean15.npy').reshape(-1,5120)[DEV//2:].astype(float)
    need(len(x)==680,'hs15')
    v=normframe(x,q)
    yield 'hs15',v@v.T
    v=unit0(B@unit0(x));yield 'hs15Both',v@v.T
def ranks(M):
    a=np.arange(680);targets=a^1
    mask=((a[:,None]//340)==(a[None,:]//340))&((a[:,None]%2)!=(a[None,:]%2))
    need((mask.sum(1)==170).all(),'candidate count')
    true=M[a,targets]
    rank=((M>=true[:,None])&mask).sum(1)
    margin=true-M[a,a^3]
    best=np.where(mask,M,-np.inf).argmax(1)
    return rank,margin,best
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    rows=names(q);data={};m={};hits={};tab=[];best={};f=fam(q)
    for j,(key,M) in enumerate(geometry(q)):
        r,m[key],best[key]=ranks(M)
        data[key]=r
        hits[key]=(r.reshape(2,85,2,2)==1).astype(float)
        if first and j%4==0:log(key,j+1,17)
    old=lines(sg.D)
    for k in ('embed','down','product'):
        need(np.allclose(m[k],[r[k] for r in old],atol=1e-10),'margin parity')
    def ctrl(k):return ['spell','embed','hs15','hs15Both',k+'AbsBoth']
    tests={k+'Both':ctrl(k) for k in ('product','down')}
    pair0,summary=sg.outcomes(q,m,tests)
    z=dict(dyad=pair0,global170={})
    scores=[]
    for key,x in hits.items():
        both=x.all((0,3))
        a=z['global170'][key]=dict(strict=int(both.sum()),genera=int(both.all(1).sum()))
        passed=key in tests
        for frame,fr in enumerate(FRAMES):
            a[fr]={}
            for n,label in enumerate(['taxon','common']):
                y=x[frame,:,:,n];r=cluster(q,y)
                gain={k:cluster(q,y-hits[k][frame,:,:,n]) for k in tests.get(key,[])}
                passed=passed and r[0]>=.25 and all(t[0]>=.05 and t[1]>0 for t in gain.values())
                a[fr][label]=dict(hit=int(y.sum()),acc=r,gain=gain)
                scores.append(dict(method=key,frame=fr,query=label,hit=int(y.sum()),n=170,
                     low=r[1],high=r[2],strict=a['strict'],both=a['genera'],dyad=pair0[key][fr]['acc'][0],
                     assignment=pair0[key][fr]['assignment'],dyadAll=pair0[key]['strict']))
        a['passed']=bool(passed)
        wrong=(m['spell']<0)
        a['spellingErrors']=dict(n=int(wrong.sum()),accuracy=float(win98(m[key][wrong]).mean()) if wrong.any() else None)
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],noun=row['noun'],genus=row['genus'],
          **{k:int(v[i]) for k,v in data.items()},**{'margin_'+k:float(v[i]) for k,v in m.items()},
          **{'best_'+k:rows[v[i]]['noun'] for k,v in best.items()}))
    log('finish',17,17)
    return z,tab,scores
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
