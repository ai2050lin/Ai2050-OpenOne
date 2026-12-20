"""Rank on old-family common names and a separate organ family subset. No output scores or color labels as features."""
import p4472_native as n
from p4472_native import (np,BASE,read,save,need,file_sha,b,ps,e,h,LS,DIM,make,layout,bf,floats,
     threadpool_limits,src,execute,check_write,json,parent,Path,HERE,digest,validate_plan)
from p4467_shared import logger
ROOT=BASE/'rank';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='4cb6958cc7f5f36e58301ecc42c2361f91c8bfb59604a5a6e61764c3d4ffbdcb'
BUDGETS=[1,8,64,256,512,1024,2048]
RULE=('P4472 observational screen only. Natural token-wise signed projection c_j=dz_j*(Wdown^T dM)_j. '
 'Fixed N rank on known common names only. Fixed P on organ family training half only, greedy balanced by count only. '
 'Use sum c over all paired tokens across discovery, independent lists per block. Equal budget 1..2048; '
 'per-token dynamic top c is an oracle using natural paired output, not deployable. '
 'Compare equally many random columns, largest |dz|*column L2 (pair-specific, independent of dM), fixed P vs N. '
 'Estimate on new flower, named scientific, organ test, same. Projection not R2. Predefined concentration screen: '
 'fixed top64 must explain >=.5 signed projection in NP and PN, at least .1 above random in each. '
 'Also freeze 64/512 intervention ids, 9998 and damage prediction baselines. CPU 1200s, 2GiB disk.')
def subsets(rows):
    counts={}
    for r in rows:
        if r['panel']=='organ':counts.setdefault(r['family'],set()).add(r['pair'])
    sides=[[],[]];nums=[0,0]
    for key in sorted(counts,key=lambda q:(-len(counts[q]),q)):
        j=int(nums[0]>nums[1]);sides[j].append(key);nums[j]+=len(counts[key])
    return dict(train=sides[0],test=sides[1])
def groups(q,s):
    rows=q['cases']
    get=lambda k:np.array([r[k] for r in rows])
    organ=get('panel')=='organ';new=get('panel')=='new';known=get('panel')=='known'
    common=get('name')=='common';train=np.isin(get('family'),s['train'])
    need(not set(get('family')[new])&set(get('family')[known]),'plant families')
    out=dict(Nfit=known&common,scientific=known&~common,new=new,Pfit=organ&train,Ptest=organ&~train,
             guard=get('panel')=='same',organ=organ,known=known)
    for group in ['new','Ptest']:
        for order in ['NP','PN']:out[group+order]=out[group]&(get('order')==order)
    for group in ['new','Ptest']:
        for alias in ['common','scientific']:out[group+alias]=out[group]&(get('name')==alias)
    return out
def design():
    q=n.data();s=dict(**subsets(q['cases']),seed=4472,budgets=BUDGETS,source=REF)
    return make(__file__,'rank','P4472 用原生下投影分解物名和部位，冻结跨科固定单元及逐词元对照',
       '少量跨物种固定单元可恢复大部分 MLP 写入差。','按训练集实际写入的有符号贡献排序，区分固定与逐题最优。',RULE,q,s,[],device='cpu')
def prior():
    need(file_sha(n.D/'index.json')==REF,'native')
    b.prior(n)
def run(q,s):
    log=logger(D,1200);log('start',0,3)
    rows=q['cases'];token,slot,mate,starts,counts=layout(rows)
    masks=groups(q,s)
    info={};N=len(token);width=max(BUDGETS)
    for j,l in enumerate(LS):
        z=bf(n.D,f'{l}_z');dot=np.load(n.D/f'{l}_dot.npy',mmap_mode='r');w=np.load(n.D/f'{l}_col.npy')
        sums={k:np.zeros(DIM) for k in ['N','P']}
        for i in range(0,N,128):
            r=np.arange(i,min(i+128,N));dz=floats(z[mate[r]])-floats(z[r])
            c=dz*dot[r]
            for name in sums:sums[name]+=c[masks[name+'fit'][token[r]]].sum(0,dtype=float)
        order={name:np.argsort(-v,kind='stable') for name,v in sums.items()}
        order['R']=np.random.default_rng(4472+l).permutation(DIM)
        oracle={key:np.empty((N,width),np.int32) for key in ['C','V']}
        values={key:np.empty((N,len(BUDGETS))) for key in ['N','P','R','C','V']}
        amount={k:np.empty(N) for k in ['norm','identity','total','gate','up','rounding']}
        g=bf(n.D,f'{l}_g');u=bf(n.D,f'{l}_u')
        for i in range(0,N,128):
            r=np.arange(i,min(i+128,N));dz=floats(z[mate[r]])-floats(z[r])
            c=dz*dot[r];mag=np.abs(dz)*w
            for k,o in [('C',c),('V',mag)]:
                oracle[k][r]=np.argsort(-o,axis=1,kind='stable')[:,:width]
            for k in values:
                ids=order[k][None,:width] if k in order else oracle[k][r]
                values[k][r]=np.take_along_axis(c,ids,1).cumsum(1,dtype=float)[:,np.array(BUDGETS)-1]
            x,y=floats(g[r]),floats(g[mate[r]])
            x=x/(1+np.exp(-np.clip(x,-80,80)));y=y/(1+np.exp(-np.clip(y,-80,80)))
            ur,ud=floats(u[r]),floats(u[mate[r]])
            amount['gate'][r]=(((y-x)*.5*(ur+ud))*dot[r]).sum(1,dtype=float)
            amount['up'][r]=(((ud-ur)*.5*(x+y))*dot[r]).sum(1,dtype=float)
            amount['total'][r]=c.sum(1,dtype=float)
            amount['rounding'][r]=amount['total'][r]-amount['gate'][r]-amount['up'][r]
            amount['norm'][r]=(mag**2).sum(1,dtype=float)
            amount['identity'][r]=(dz**2).sum(1,dtype=float)
        for k in oracle:need(np.array_equal(oracle[k],oracle[k][mate]),'symmetric')
        np.savez(D/f'rank{l}.npz',**order,**{k:v[:,:512] for k,v in oracle.items()})
        np.savez(D/f'amount{l}.npz',**amount,**values)
        info[str(l)]={k:v[:16].tolist() for k,v in order.items()}
        log('B'+str(l),j+1,3)
    save(D/'top.json',info)
def score(q,s,first):
    rows=q['cases'];token,slot,mate,starts,counts=layout(rows)
    masks=groups(q,s)
    ref=[json.loads(x) for x in (n.D/'case_results.jsonl').read_text('utf8').splitlines()]
    result={};stats=[];table=[]
    for l in LS:
        with np.load(D/f'amount{l}.npz') as f:vals={k:np.add.reduceat(f[k],starts,axis=0) for k in f.files}
        target=np.array([v['energy'+str(l)] for v in ref])
        result[str(l)]={}
        for name,mask in masks.items():
            base=target[mask].sum()
            need(base>0,'nonzero')
            p={k:v[mask].sum(0)/base for k,v in vals.items()}
            entry=dict(n=int(mask.sum()),pairs=len({rows[i]['pair'] for i in np.where(mask)[0]}),
                gate=float(p['gate']),up=float(p['up']),rounding=float(p['rounding']),total=float(p['total']))
            result[str(l)][name]=entry
            for j,budget in enumerate(BUDGETS):
                stats.append(dict(layer=l,group=name,budget=budget,**{z:y for z,y in entry.items() if not z.endswith('64')},**{k:float(p[k][j]) for k in 'NPRCV'}))
                if budget==64:entry.update({k+'64':float(p[k][j]) for k in 'NPRCV'})
        for name,k in [('new','N'),('Ptest','P')]:
            test=[result[str(l)][name+o] for o in ['NP','PN']]
            result[str(l)][name]['pass64']=all(v[k+'64']>=.5 and v[k+'64']-v['R64']>=.1 for v in test)
        for i,r in enumerate(rows):
            table.append(dict(case_id=r['case_id'],layer=l,panel=r['panel'],pair=r['pair'],target=target[i],
                  **{k:v[i].tolist() for k,v in vals.items()}))
    return result,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,2)
