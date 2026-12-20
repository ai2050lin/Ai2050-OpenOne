"""Post-hoc decomposition of min/max failure at fixed .50 score cut. No GPU or weight edits."""
import p4478_transfer as tr, p4478_frontier as fr
from p4478_transfer import (fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
ROOT=BASE/'threshold';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='6b953d32c49e1ec1fb695cf509ed78f0d35809712585f5ff135f3d81e42f504e'
RULE=('Exploration after seeing P4478 transfer. Old direction fixed. No shift. Part >=.50 (decision, not probability) '
 'times continuous Z,L28*Z, L30*Z, Z squared; or part and address >=.50; continuous ramp between .35 and .65. '
 'Compare address alone, single and conjunctions. Same 3548 guards. Report stable (all 4 correct fresh / 8 correct '
 'both) separately, paired same-reference, aliases from old top-1 vs supplied. Diagnose separation by minimum '
 'target minus maximum signed nontarget; positive gap only shows post-hoc cut exists. External gates; no edit. '
 'No claim of independent evidence. CPU 1GiB 1800s.')
def design():
    plan,q,s=make(__file__,'threshold','P4478 分开部位判别和幅度残留，并核对稳定答对的物种',
      '连续分数残留能单独造成联合保护失败，固定阈值可能改变判断。',
      '同一旧方向上分开部位与身份，比较外部决策、缓坡和连续调制，按稳定性分层。',
      RULE,fresh.data(),dict(ref=REF,seed=4475),['p4478_lock.py','p4478_fresh.py','p4478_transfer.py'],False,[28,30,34],'Exposed P4478 terminal scores.')
    plan['dataset']['exposure']='All inputs and scores exposed. Exploratory only.'
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(tr.D/'index.json')==REF,'prior')
    b.prior(tr);b.prior(fresh)
def run(q,s):
    log=logger(D,1800);log('derive',0,1)
    name=read(lock.D/'names.json')
    curr=[v for v in lines(fresh.D) if v['group']=='main' and v['field']=='flower']
    old=[v for v in lines(n.D) if v['stage']=='main']
    need([v['taxon'] for v in curr]==np.repeat(name,4).tolist() and [v['name'] for v in old]==[v['noun'] for v in p.data()['cases']],'subjects')
    need([v['taxon'] for v in p.data()['cases']]==np.array(name).reshape(170,2)[:,None,:].repeat(4,1).ravel().tolist(),'old')
    np.savez(D/'known.npz',old=np.array([v['strict'] for v in old]).reshape(170,4,2).all(1).ravel(),
        new=np.array([v['strict'] for v in curr]).reshape(340,4).all(1))
    log('done',1,1)
def rules(P,a,h,z,m):
    G=(P>=.5)
    yield 'SoftProd',P*a*z
    yield 'GateProd',G*a*z
    yield 'GateZ',G*z
    yield 'GateZ2',G*z*z
    yield 'GateHProd',G*h*z
    for name,x in [('L28',a),('L30',h),('Z',z),('M',m),('LZ',np.minimum(a,z)),('HZ',np.minimum(h,z))]:
        yield 'Raw'+name,x
        yield 'Part'+name,G*x if name!='Z' else np.where(G,x,0.)
        yield 'Step'+name,G&(x>=.50)
        yield 'Ramp'+name,G*np.clip((x-.35)/.30,0.,1.)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    sample=[v for v in q['cases'] if v['stage']=='main'][:1360:4]
    targets=np.array([v['taxon'] for v in sample])
    rows=[v for v in q['cases'] if v['stage']=='main']
    labels=np.array([u['taxon'] for u in rows]);field=np.array([u['field']=='flower' for u in rows])
    own=(targets[:,None]==labels)&field
    known=np.load(D/'known.npz');new=known['new'];both=new&known['old']
    same=np.array([x['panel']=='same' for x in sample])
    pick=np.array(read(fit.D/'anchors.json')['pick'])==np.arange(340)
    groups=dict(all=same|~same,same=same,stable=new,stable8=both,same8=both&same,matched=pick,wrong=~pick)
    P=np.load(tr.D/'part.npy');data=[np.load(tr.D/(k+'.npz'))['scores'] for k in ['L28','L30','Z','Minimax']]
    stats=[];tab=[];report=dict(known4=int(new.sum()),known8=int(both.sum()),part_errors=int(((P>=.5)!=field).sum()),
        fruit_above10=int((P[~field]>.1).sum()),nfruit=int((~field).sum()),flower_min=float(P[field].min()),fruit_max=float(P[~field].max()))
    for j,mode in enumerate(['supplied','auto']):
        for tag,x in rules(P,*(d[j*340:(j+1)*340] for d in data)):
            x=x.astype(float,copy=False);z,_=tr.rates(x)
            top=np.where(own,-np.inf,x).max(1)
            gap=z['own']-top
            for g,m in groups.items():
                pair=m.reshape(-1,2).all(1)
                stats.append(dict(mode=mode,method=tag,group=g,n=int(m.sum()),**{k:int(z[k][m].sum()) for k in
                    ['target','flower','part','novel','full']},separable=int((gap[m]>0).sum()),pairs=int(pair.sum()),
                    passed_pairs=int((pair&z['full'].reshape(-1,2).all(1)).sum())))
            for i,v in enumerate(sample):
                tab.append(dict(mode=mode,method=tag,taxon=v['taxon'],stable4=bool(new[i]),stable8=bool(both[i]),
                   matched=bool(pick[i]),max_signed=float(top[i]),gap=float(gap[i]),**{k:a[i].item() for k,a in z.items()}))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
