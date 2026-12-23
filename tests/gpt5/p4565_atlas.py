"""Generate aggregate tensors, preserving paired estimates and row lineage outside of the client."""
from p4565_base import *
from functools import lru_cache
def raw(key):
    x=np.load(OLD/'capture/local'/(key+'.npy'),mmap_mode='r')
    return (x.view('<u2').astype('<u4')<<16).view('<f4')
@lru_cache(None)
def resampling(ids):
    labels,index=np.unique(ids,return_inverse=True)
    w=np.random.default_rng(4565).multinomial(len(labels),np.full(len(labels),1/len(labels)),2000)
    count=w[:,index].astype(float)
    return count/count.sum(axis=1,keepdims=True)
def memberships(test,valid,rows):
    v=np.asarray(test['cases'],int)
    mask=valid[v].all((1,2))
    ids=[rows[j]['family']if test['cluster']=='family'else rows[j]['obj']for j in v[mask,0,0]]
    return v[mask],tuple(ids),np.flatnonzero(mask).tolist()
def protocol():
    old=jsonread(OLD/'capture/offline_plan.json')
    return dict(phase=4565,offline=True,center=False,archive=False,device='CPU',gpu=False,weights=False,start=clock(),snapshot=old['snapshot'],
        source=BASE,kernel=KERNEL,roster=ROSTER,software=[sys.version,np.__version__,platform.platform()],
        code={p.name:sha(p)for p in [Path(__file__),Path(__file__).with_name('p4565_base.py')]},
        provenance=dict(old['provenance'],seed=4565,git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()),
        design=dict(scope='Historical panels. All recorded prompts, exploratory. P4563 implicit English colors. No independent lockbox or new interventions.',
            unit='Per object average of paired unit minima of within-query squared energy shares. Write includes squared down-projection norms. Strictly previous name mass, pre-O weighted V norm and SDPA norm are separate. Exclude entire owner when any branch has zero mass. No sample-dependent threshold.',
            primary='Compare NP vs PN in same-part-pair task and true vs matched wrong names in both directions. B0,B7,B12,B19 name and query, lexical controls equal lengths and strict subset. 2000 owner or family bootstrap draws. No intervals when dependent donor pool outside family or <5 clusters. No significance claims for scanned layers.',
            gates='Reproduce old unweighted z overlaps within 2e-6. Equal prefix all finite supported metrics within 3e-6. No jitter or invented zeros. No claim of a semantic identity route absent superiority to controls.',
            modes=MODES,budgetGiB=2))
def generate():
    check_write(P,2*2**30)
    D.mkdir(exist_ok=True)
    OUT.mkdir()
    plan=protocol();save(D/'plan.json',plan)
    start=time.monotonic()
    def progress(text,i,n):
        elapsed=time.monotonic()-start
        line=f'{clock()} {text} {i}/{n} elapsed_s={elapsed:.2f} ETA_s={elapsed*(n-i)/max(1,i):.2f}'
        print(line,flush=True)
        with (OUT/'progress.log').open('a',encoding='utf8')as log:print(line,file=log,flush=True)
        check_write(OUT,1*2**30)
    progress('check hashes',0,42)
    prev=sources()
    cat,k,a=materials();rows=cat['rows'];tests=groups(rows,k,a)
    save(D/'contrasts.json',tests)
    with(OLD/'measure/local/overlap.csv').open(encoding='utf-8-sig')as f:
        ref={(x['panel'],x['context'],int(x['layer']),x['place']):x for x in csv.DictReader(f)}
    doc=dict(schema='color_cohort.v1',source=BASE,snapshot=cat['snapshot'],tokenizer=cat['tokenizer'],plan=sha(D/'plan.json'),groups=tests,modes=MODES,
        rows=[{k:v[k]for k in ('key','obj','label','part','gold','variant','order','form','text','pos','group')}|dict(pred=v['pred'][0]) for v in rows],
        colors=cat['colors'],slices={},availability={},controls={})
    for name,stage in [('effects','measure'),('identity','audit'),('paths','measure'),('behavior','measure')]:
        with(OLD/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:
            doc['controls'][name]=[v for v in csv.DictReader(f)if (name!='effects'or v['scope']=='correct') and (name!='identity'or v['change']=='1')and(name!='paths'or v['metric']=='H'and v['form']=='both'and v['arm'].endswith('Tail'))]
    weights=np.fromfile(OLD/'columns/local/norm2.bin',dtype='<f4').reshape(40,17408)
    route=np.load(OLD/'view/local/route.npy',mmap_mode='r')
    counts=np.array([x['pos'][5]-x['pos'][4]+1 for x in rows])
    base=np.load(OLD/'capture/local/embedding.npy')/counts[:,None].astype('f4')
    progress('P4563 checked',1,42)
    tested=0
    with (OUT/'tiles.bin').open('xb')as fp,(OUT/'profile.csv').open('x',encoding='utf-8',newline='')as csvout:
        report=csv.writer(csvout)
        keys=['n','clusters','first','second','gap','lo','hi','cosA','cosB']
        report.writerow(['mode','pos','block','contrast',*keys])
        def emit(mode,p,b,x,coef=None):
            nonlocal tested
            val=x.copy(order='C')
            norms=np.sqrt(np.einsum('ij,ij->i',val,val,dtype=float))[:,None]
            np.square(val,out=val)
            if coef is not None:val*=coef
            sums=val.sum(1,dtype=float)
            ok=sums>0
            val/=np.where(ok,sums,1)[:,None]
            need(ok.all() or mode in ['route','value'],'empty')
            need(np.isfinite(val).all()and val.shape==(2648,MODES[mode]),mode)
            unit=x/np.where(ok[:,None],norms,1).astype('f4')
            tile=np.zeros((len(tests),2,val.shape[1]),'<f4')
            result=[]
            for t,test in enumerate(tests):
                ids,strata,kept=memberships(test,ok,rows)
                key=test['key'];n=len(ids);nc=len(set(strata))
                cid=mode+str(p)+key
                if cid in doc['availability']:need(doc['availability'][cid]==kept,'availability')
                else:doc['availability'][cid]=kept
                if n:
                    def score(side):
                        i=ids[:,:,side].reshape(-1);j=ids[:,:,side+1].reshape(-1)
                        cos=np.einsum('ij,ij->i',unit[i],unit[j],dtype=float).mean()
                        z=np.minimum(val[i],val[j])
                        tile[t,side//2]=z.mean(0,dtype=float)
                        return z.sum(1,dtype=float).reshape(n,-1).mean(1),float(cos)
                    av,ca=score(0);bv,cb=score(2);delta=av-bv
                    lo,hi=np.quantile(resampling(strata)@delta,[.025,.975]).tolist()if nc>=5 and test['cluster']!='descriptive'else(None,None)
                    vals=[n,nc,float(av.mean()),float(bv.mean()),float(delta.mean()),lo,hi,ca,cb]
                    if mode=='z'and test['ref']:
                        old=ref[(*test['ref'],b,['name','query'][p])]
                        need(abs(vals[2]-float(old['first']))<2e-6 and abs(vals[3]-float(old['second']))<2e-6,'prior overlap '+key)
                        tested+=1
                    if not p and test['ref']and test['ref'][1]=='NPvsPN':
                        need(np.max(abs(av-1))<3e-6,'future leakage')
                else:vals=[0,0]+[None]*7
                result.append(vals)
                report.writerow([mode,p,b,key,*vals])
            rawbytes=tile.tobytes()
            skey=mode+'-'+str(p)+'-'+str(b)
            doc['slices'][skey]=[fp.tell(),len(rawbytes),hashlib.sha256(rawbytes).hexdigest(),result]
            fp.write(rawbytes)
        emit('mean',0,0,base)
        for b in range(41):
            # L0 here means the actual last name piece, unlike the separate mean summary.
            for mode in ('hs','gate','z') if b<40 else ('hs',):
                x=raw(mode+str(b))
                for pos in [0,1]:
                    if mode=='hs'and b<40:
                        for j,m in enumerate(['route','value','head']):emit(m,pos,b,route[:,b,pos,:,j])
                    emit(mode,pos,b,x[:,pos])
                    if mode=='z':emit('write',pos,b,x[:,pos],weights[b])
                del x
            fp.flush();csvout.flush();progress('L'+str(b),b+2,42)
    need(tested==560,'old checks')
    doc.update(summaryFields=keys,bytes=(OUT/'tiles.bin').stat().st_size,matchedChecks=tested)
    save(OUT/'groups.json',doc)
if __name__=='__main__':
    try:generate()
    except Exception as ex:
        if OUT.exists()and not(OUT/'index.json').exists():save(OUT/'index.json',dict(state='failed',error=str(ex),end=clock()))
        raise
    names=['progress.log','profile.csv','tiles.bin','groups.json']
    save(OUT/'index.json',dict(state='completed',files={s:sha(OUT/s)for s in names},plan=sha(D/'plan.json'),contrasts=sha(D/'contrasts.json'),end=clock()))
    print('groups',sha(OUT/'groups.json'),flush=True)
