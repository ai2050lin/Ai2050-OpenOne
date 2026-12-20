"""No new key fitting. Apply previously frozen B34 addresses to reserve products only."""
import p4467_shared as sh,p4466_native as ref,p4466_address as oldaddr
import p4467_grade as grade,p4467_forecast as fc
from p4467_shared import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f,nat,interval)
ROOT=BASE/'risk';PF=ROOT/'preflight.json';D=ROOT/'local'
MODES=['common','aliases']
RULE=('Test before-model P4467-panel forecast unchanged. P4466 project raw keys, common or aliases, '
 'and the same fixed purple direction. On saved unedited input compute actual BF16 merged down '
 'projection minus original BF16 output, magnitude divided by norm u, plus projection and ideal '
 'a dot z. Verify residual recombination bitwise on 1024 final rows. Main 56 reserve species. '
 'Per direction worst species over eight final same-field prompts. Top7 recall among 56. '
 'Ties on damage count only when all maxima included, forecast ties by symbol. Genus first '
 'then token Jaccard vs lex only and family then Jaccard. Require >=80%, improvement >=.10 '
 'and paired source-family bootstrap lower >0 rechoose stronger baseline in each draw, '
 '4000 draws seed4467. Predeclared aliases primary. Secondary all 64, different field, prefix, '
 'over .10 times P4466 target-min, same-genus contrast among sharing and non-sharing held '
 'common names (exclude targets without controls), and top7 count of any dangerous species. '
 'Known inputs only, new natural products. Not actual behavior change. CUDA>=8GiB,host>=7GiB, '
 '1800s 2GiB.')
def design():
    return sh.design(__file__,[HERE/'p4467_grade.py',HERE/'p4467_forecast.py']+[HERE/('p4466_'+k+'.py') for k in ['project','native','address']],
        'P4467 先排名后复核 B34 原生精度在未拟合物种的干扰峰值与漏报',
        '同属优先名单能覆盖八成最大受扰新物种。','用旧地址和写入方向，按物种汇总不同前缀和末位的改变量。',
        RULE+' '+fc.RULE,'risk',dict(modes=MODES,prior=file_sha(f.pr.D/'index.json'),forecast=file_sha(f.D/'forecast.json'),
             pending=file_sha(fc.D/'index.json')),True)
def prior():
    sh.prior();b.prior(f.pr);b.prior(ref);b.prior(fc)
def compute(q,s):
    import torch as t
    from torch.nn.functional import linear,pad
    log=oldaddr.loggers(D,1800)
    W,d,meta=ref.weights(q)
    need(np.array_equal(d.cpu().numpy(),np.load(ref.D/'direction.npy')),'u')
    ix,z=nat.zmap()
    count=len(z)
    Z=pad(t.from_numpy(np.array(z)).view(t.bfloat16).cuda(),(0,0,0,(-count)%512))
    def product(weights):return t.cat([linear(xx,weights) for xx in Z.split(512)])
    original=product(W)
    post=np.concatenate([np.load(nat.D/(k+'_B34.npz'))['post'] for k in ['pilot','main']])
    hs=np.concatenate([sh.field(35,nat.D,g)[:,-1] for g in ['pilot','main']])
    residual=t.from_numpy(post).view(t.bfloat16).cuda()+original[ix[:,-1]]
    need(np.array_equal(residual.view(t.uint16).cpu().numpy(),hs),'original')
    meta.update(original=len(hs),unique=count)
    save(D/'origin.json',meta)
    base=W.float()
    norm=d.norm();unit=d/norm
    log('base',1,94)
    arrays={}
    with np.load(f.pr.D/'keys.npz') as oldkeys:
        for n,mode in enumerate(MODES):
            keys=t.from_numpy(oldkeys[mode]).cuda()
            arrays[mode+'_raw']=(keys@Z[:count].double().T).cpu().numpy()
            vals=[]
            for i,row in enumerate(keys.float()):
                diff=product(t.addr(base,d,row).bfloat16()).float().sub_(original)
                vals.append((t.stack([diff@unit,diff.norm(dim=1)],1)[:count]/norm).cpu().numpy())
                if i%10==0:log(mode,2+n*46+i,94)
            arrays[mode]=np.stack(vals)
    np.savez(D/'measure.npz',**arrays)
    log('done',94,94)
def bootstrap(rows):
    fam=[v['source_family'] for v in rows]
    groups,idx=np.unique(fam,return_inverse=True)
    counts=np.random.default_rng(4467).integers(0,len(groups),(4000,len(groups)))
    def hit(name):
        x=np.array([v[name+'_hit'] for v in rows])
        return np.bincount(idx,weights=x)[counts].sum(1)/np.bincount(idx)[counts].sum(1)
    gain=hit('genus')-np.maximum(hit('family'),hit('lex'))
    return [float(x) for x in np.quantile(gain,[.025,.975])]
def overview(rows):
    out={tag:sum(r[tag+'_hit'] for r in rows) for tag in ['lex','family','genus']}
    out.update(n=len(rows),gap=(out['genus']-max(out['lex'],out['family']))/len(rows),
        interval=bootstrap(rows),directions_over=sum(r['bad']>0 for r in rows),any_miss=sum(r['miss']>0 for r in rows),
        nbad=sum(r['bad'] for r in rows),miss=sum(r['miss'] for r in rows),
        peer_available=sum(r['genus_available'] for r in rows),worst_genus=sum(r['worst_genus'] for r in rows),
        raw_median=float(np.median([r['raw_peak'] for r in rows])),median=float(np.median([r['peak'] for r in rows])),
        other_median=float(np.median([r['other'] for r in rows])),prefix_median=float(np.median([r['prefix'] for r in rows])),
        violated_prefix=sum(r['prefix']>r['limit'] for r in rows))
    out['passed']=out['genus']/len(rows)>=.8 and out['gap']>=.1 and out['interval'][0]>0
    return out
def score(q,s,first):
    import json
    forecast=read(f.D/'forecast.json')
    original=[json.loads(v) for v in (f.pr.D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    questions=b.data()[0]['cases']
    ix,z=nat.zmap()
    summary={};all_rows=[];detail=[]
    with np.load(D/'measure.npz') as file:
        for mode in MODES:
            arr=file[mode];raw=file[mode+'_raw']
            need(np.isfinite(arr).all() and np.max(np.abs(arr[:,:,0])-arr[:,:,1])<1e-5,'norm')
            for n,i in enumerate(s['endpoints']):
                x=questions[i];target=next(v for v in original if v['label']==mode+'_merge' and v['index']==i)
                allow=target['min8']*.10
                names=[f.near.tokens(questions[t]) for t in [i,i+8] if mode=='aliases' or t==i]
                measured=[]
                for v in forecast:
                    if v['mode']!=mode or v['ep']!=i:continue
                    j=v['dest']*16+i%2
                    other=q['cases'][j]
                    need(v['symbol']==other['symbol'] and other['field']==x['field'],'label')
                    ids=subjects(j)
                    peak=arr[n,ix[ids,-1],1]
                    h=int(ids[peak.argmax()])
                    pre=ix[ids,:-1];positions=pre[pre>=0]
                    spill=float(peak.max())
                    measured.append(dict(v,source=x['symbol'],field=x['field'],name=other['noun'],
                        worst_case=q['cases'][h]['case_id'],peak=spill,common_peak=float(peak[:4].max()),
                        overlaps=bool(f.near.sim(f.near.tokens(other),names)),
                        raw_peak=float(np.max(np.abs(raw[n,ix[ids,-1]]))),projected=float(np.max(np.abs(arr[n,ix[ids,-1],0]))),
                        prefix=float(arr[n,positions,1].max()),other=float(arr[n,ix[ids^1,-1],1].max()),
                        limit=allow,over=spill>allow,qualified=target['min8']>=.50))
                detail+=measured
                for group in ('main','all'):
                    items=[v for v in measured if group=='all' or v['stage']==group]
                    need(len(items)==(56 if group=='main' else 64),'available')
                    peak=max(v['peak'] for v in items)
                    candidates=[v for v in items if v['peak']==peak]
                    scores={tag+'_hit':all(0<v[tag+'_'+group]<=7 for v in candidates) for tag in ['lex','family','genus']}
                    all_rows.append(dict(mode=mode,group=group,source_family=x['family'],source=x['symbol'],
                        field=x['field'],index=i,worst=','.join(v['symbol'] for v in candidates),peak=peak,
                        limit=allow,worst_genus=all(v['genus'] for v in candidates),genus_available=any(v['genus'] for v in items),
                        bad=sum(v['over'] for v in items),miss=sum(v['over'] and v['genus_'+group]>7 for v in items),
                        raw_peak=max(v['raw_peak'] for v in items),other=max(v['other'] for v in items),
                        prefix=max(v['prefix'] for v in items),qualified=target['min8']>=.50,**scores))
            for group in ('main','all'):
                out=overview([v for v in all_rows if v['mode']==mode and v['group']==group])
                for lex in (False,True):
                    diff=[];count=0
                    for i in s['endpoints']:
                        rows=[v for v in detail if v['mode']==mode and v['ep']==i and (group=='all' or v['stage']==group)
                              and v['overlaps']==lex]
                        y=[[v['common_peak'] for v in rows if v['genus']==g] for g in [True,False]]
                        if all(y):
                            diff.append(float(np.median(y[0])-np.median(y[1])))
                            count+=len(y[0])
                    out['shared' if lex else 'disjoint']=dict(genus_rows=count,n=len(diff),positive=sum(v>0 for v in diff),
                            median=float(np.median(diff)) if diff else None)
                summary[mode+'_'+group]=out
    return dict(results=summary,primary=summary['aliases_main'],internal=grade.evaluate(D,detail),
                scope='Local magnitude, no output prediction.'),detail,all_rows
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,prior,True,2)
