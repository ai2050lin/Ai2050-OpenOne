"""Same-host P4466 read-back. CPU replay of every score and direct recomputation of all linear responses."""
from fractions import Fraction as F
import time,sys
from threadpoolctl import threadpool_limits
import p4466_run as b,p4466_witness as w,p4466_address as a,p4466_capacity as c
import p4466_measure as ev,p4466_native as nat,p4466_project as p
from p4466_run import k,need,file_sha,src,read,save,BASE,np,f64,u,subjects,host,parent,check_write,Path
def witnesses(q,s):
    Z=f64(u.source('B34','product')[:,b.NINE])
    P=f64(k.prefix()[:,b.NINE])
    ids=set(i for i in s['guards'] if q['cases'][i]['form']==0)
    ix=np.load(k.D/'prefix_map.npy')[sorted(ids)]
    eligible={-1-int(i) for i in np.unique(ix) if i>=0}
    vals=read(w.D/'witness.json')
    need(len({(v['support'],v['index'],v['group']) for v in vals})==276,'identities')
    count=0
    for v in vals:
        i=v['index'];r=v['proof'];pre=v['group']=='prefix'
        need(i in s['endpoints'] and set(r['rows'])<=(eligible if pre else ids),'membership')
        if v['group']=='same_field':need(all(q['cases'][j]['field']==q['cases'][i]['field'] for j in r['rows']),'field')
        terms=list(zip(r['rows'],map(F,r['coeff']),strict=True))
        for dim in ([8] if v['support']=='unit' else range(9)):
            err=sum(c*F(float(P[-1-j,dim] if pre else Z[j,dim])) for j,c in terms)-F(float(Z[i,dim]))
            need(err==0,'fraction identity')
            count+=1
    return count
def verify_rows(q,s):
    rows=q['cases'];ix=np.load(k.D/'prefix_map.npy')
    need(len(s['families'])==21 and len(set(rows[i]['symbol'] for i in s['endpoints']))==40,'independent count')
    for n,i in enumerate(s['endpoints']):
        r=rows[i]
        expected=[j for j,x in enumerate(rows) if x['symbol']==r['symbol'] and x['field']==r['field']]
        need(expected==subjects(i).tolist(),'target addresses')
        j=s['endpoints'][n^1]
        need(rows[j]['symbol']!=r['symbol'] and rows[j]['field']==r['field'] and rows[j]['gold']==r['gold']!=7,'pair')
    for arm in p.ARMS:
        pool,extra,T,pres=p.plan(q,s,arm,ix)
        for n,i in enumerate(s['endpoints']):
            name=rows[i]['symbol']
            seen=np.r_[pool,extra[n]]
            allowed=[j for j,x in enumerate(rows) if (arm=='all' or x['form']==0) and
                     (arm in ('all','roster') or x['family'] not in s['families'] or
                      (x['symbol']==name and (arm!='common' or x['name']=='common')))]
            need(sorted(seen)==allowed and sorted(T[n])==sorted(set(allowed)&set(subjects(i))),'excluded')
            need(set(pres[n])==set(ix[allowed].ravel())-{-1},'prefix membership')
def raw(log):
    A=[];Y=[]
    for module in [a,p]:
        with np.load(module.D/'keys.npz') as X,np.load(module.D/'responses.npz') as F0:
            need(X.files==F0.files,'arm list')
            for key in X.files:
                A.append(X[key]);Y.append(F0[key])
    A.append(np.load(c.D/'keys.npy'));Y.append(np.load(c.D/'responses.npy'))
    mat=np.vstack(A)
    ref=np.vstack(Y)
    del A,Y
    offset=0;err=0.
    for block in [u.source('B34','product'),k.prefix()]:
        for start in range(0,len(block),512):
            z=f64(block[start:start+512])
            end=offset+len(z)
            diff=np.max(np.abs(mat@z.T-ref[:,offset:end]))
            need(diff<1e-8,'dot')
            err=max(float(diff),err)
            offset=end
            if offset%4096==0 or offset==ref.shape[1]:log('direct',offset,ref.shape[1])
    need(offset==ref.shape[1] and len(mat)==24*46,'count')
    return dict(positions=offset,addresses=len(mat),products=offset*len(mat),max_abs_error=err)
def joint(s):
    checked={}
    with np.load(p.D/'responses.npz') as ideal,np.load(p.D/'merged.npz') as BF:
        summary=read(p.D/'conclusion.json')['groups']
        for arm in p.ARMS:
            rows=[]
            for n,i in enumerate(s['endpoints']):
                ids=np.arange(25686)
                T=subjects(i)
                mask=~np.isin(ids,T)
                a0=ideal[arm][n]
                y=BF[arm][n].astype(float)
                low=a0[T].min()
                lowb=y[T,0].min()
                ok=low>=.5 and np.abs(a0[mask]).max()<=.10*low
                okb=lowb>=.5 and y[mask,1].max()<=.10*lowb
                rows.append(ok and okb)
            ok=np.array(rows).reshape(-1,2)
            g=next(g for g in summary if g['label']==arm+'_merge')
            need(int(ok.sum())==g['joint'] and int(ok.all(1).sum())==g['joint_pairs'],'joint')
            checked[arm]=dict(count=int(ok.sum()),pairs=int(ok.all(1).sum()))
    return checked
@threadpool_limits.wrap(limits=6)
def main():
    target=BASE/'verification.json'
    check_write(BASE,2**20)
    start=time.monotonic()
    def log(tag,n,total):
        dt=time.monotonic()-start
        msg=f'{parent.now()} {tag} {n}/{total} elapsed_s={dt:.2f} ETA_s={dt*(total-n)/n if n else None}'
        print(msg,flush=True)
        with (BASE/'audit.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
    log('start',0,6)
    k.verify_data()
    q,s=b.data()
    results={}
    for n,mod in enumerate((k,w,a,c,nat,p),1):
        b.prior(mod)
        fn=ev.score if mod==a else mod.score
        host.write(mod.D,*fn(q,s,False),first=False)
        need(src.inventory(mod.D)==read(mod.D/'index.json')['files'],'score inventory')
        pf=read(mod.PF);idx=read(mod.D/'index.json')
        need(idx['run_id'] is None,'local')
        results[mod.ROOT.name]=dict(index=file_sha(mod.D/'index.json'),plan=pf['plan_sha256'],
             receipt=pf['preflight_id'],check=file_sha(mod.PF),start=idx['start'],end=idx['end'])
        log(mod.ROOT.name,n,6)
    verify_rows(q,s)
    exact=witnesses(q,s)
    verified=joint(s)
    replay=raw(log)
    report=dict(verified=True,scope='Same machine CPU audit, no new evidence or blind confirmation.',
                runs=results,source=file_sha(Path(__file__)),scalar_identities=exact,raw=replay,
                joint=verified,model=q['snapshot']['model_snapshot'],tokenizer=q['snapshot']['tokenizer_sha256'])
    if not target.exists():save(target,report)
    need(read(target)==report,'report')
    log('done',6,6)
    print(file_sha(target),replay,verified)
if __name__=='__main__':main()
