"""P4541. Exposed Qwen3 material; deterministic offline provenance and contrasts."""
from p4540_check import *
import traceback
from contextlib import contextmanager
from functools import lru_cache
DIR=BASE/'p4541'
PRE='7491a143620a6dc35d31bf391d1997cf51a9a8bb141f0e1df2c923acf0394337'
def center(x):return x-x.mean(-1,keepdims=True)
def sq(x):return (x*x).sum(-1)
def dot(a,b):return (a*b).sum(-1)
def win(x):return np.where((x==np.max(x,-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
def unpack(x):return (x.astype(np.uint32)<<16).view(np.float32).astype(float)
def fr(y,p):return 1-sq(y-p).sum()/sq(y).sum()
def fields(rr):
    x=getdata(rr);L=x['L'];F,H,A,B=[center(L[:,j])for j in range(4)]
    x.update(f=F,Y=H-F,U=A-F,V=B-F,I=(H-B)-(A-F),J=A+B-2*F,
        heads=[unpack(x['detail']['clean'+str(l)])for l in HEAD])
    require(np.allclose(x['Y'],x['J']+x['I'],atol=1.e-12),'inclusion-exclusion')
    return x
@lru_cache(None)
def origin():
    check_write(DIR,6*2**30);require(sha(R/'audit.json')==PRE,'prior');a=read(R/'audit.json')
    for key,h in a['code'].items():require(sha(HERE/key)==h,key)
    for k in ['pilot','eval']:
        root=R/k;ix=root/'local/index.json'
        require(sha(ix)==a['runs'][k]['index']and sha(root/'offline_plan.json')==read(ix)['plan']==a['runs'][k]['plan'],'chain')
    return a
def plan(spec,names,uses=()):
    a=origin()
    p=read(R/'eval/offline_plan.json')
    dep={n:stage(n) for n in uses}
    versions={**p['code'],**a['code'],**{k:sha(HERE/k)for k in ['p4541_base.py',*['p4541_'+n+'.py' for n in names]]}}
    require(all(sha(HERE/k)==h for k,h in versions.items()),'code')
    v=dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),model_path=str(MODEL),model_revision=model_revision(MODEL),seed=4540)
    require(not check_provenance(dict(provenance=v)),'provenance')
    return dict(phase=4541,parent=PRE,dependencies=dep,code=versions,software=[sys.version,np.__version__],
        snapshot=p['snapshot'],choices=p['choices'],provenance=v,offline=True,receipt=None,design=spec)
def stage(n):
    root=DIR/n;d=root/'local';ix=read(d/'index.json');p=read(root/'offline_plan.json')
    require(ix['state']=='completed' and sha(root/'offline_plan.json')==ix['plan'] and p['parent']==PRE and p['offline'],'identity')
    require(ix['files']==files(d) and not check_provenance(ix)and all(sha(HERE/k)==h for k,h in p['code'].items()),'inventory '+n)
    return sha(d/'index.json')
def files(d):return {q.name:sha(q) for q in d.iterdir()if q.name!='index.json'}
@contextmanager
def output(n,p):
    root=DIR/n;d=root/'local';d.mkdir(parents=True);save(root/'offline_plan.json',p)
    ix=dict(start=now(),plan=sha(root/'offline_plan.json'),state='running',provenance=p['provenance'])
    save(d/'index.json',ix)
    try:
        print(now(),n,'start',flush=True)
        with threadpool_limits(limits=3):yield d
        ix['state']='completed'
    except BaseException:
        ix.update(state='failed',error=traceback.format_exc());raise
    finally:
        ix.update(end=now(),files=files(d));save(d/'index.json',ix)
        print(now(),n,ix['state'],sha(d/'index.json'),flush=True)
def group(f,g=None):
    # Uniform individual or uniform genus. Whole-family resampling.
    f=np.asarray(f)
    if g is not None:
        g,first,inv,n=np.unique(g,return_index=True,return_inverse=True,return_counts=True)
        require((f[first][inv]==f).all(),'nested clusters')
        f=f[first]
    fam,id2=np.unique(f,return_inverse=True)
    w=np.random.default_rng(4540).multinomial(len(fam),np.full(len(fam),1/len(fam)),4000)
    def estimate(X):
        x=np.stack(X,1).astype(float)
        if g is not None:x=np.stack([np.bincount(inv,z)/n for z in x.T],1)
        S=np.stack([np.bincount(id2,z) for z in x.T],1)
        return np.concatenate([S.sum(0,keepdims=True),w@S],0)
    return estimate
def bounds(row,k,x):
    require(np.isfinite(x).all(),k)
    row[k],row[k+'Lo'],row[k+'Hi']=map(float,[x[0],*np.quantile(x[1:],[.025,.975])])
def ratios(row,agg,**kw):
    items=list(kw);v=agg([a for pair in kw.values()for a in pair])
    for j,k in enumerate(items):
        t=v[:,2*j+1];require((t>0).all(),k+' no denominator')
        bounds(row,k,v[:,2*j]/t)
def grids(x):
    r=x['meta'];lookup={v:i for i,v in enumerate(r['qid'])}
    panel=meta()[2];u=panel['U'];keep=np.isin(u[:,0,0],r['qid'])
    ids=np.flatnonzero(keep);arr=np.vectorize(lookup.__getitem__)(u[keep])
    require(np.array_equal(r['subject'][arr],np.broadcast_to(ids[:,None,None],arr.shape)),'axes')
    pairs={k:np.vectorize(lookup.__getitem__)(u[panel['pair'][panel['scope_'+k]]]) for k in ('primary','same')}
    return arr,pairs
def check41(d,name,rows,write):
    if write:tables(d/name,rows)
    else:
        with (d/name).open(encoding='utf-8-sig',newline='') as f:
            require(list(csv.DictReader(f))==[{k:str(v)for k,v in row.items()}for row in rows],name)
def cpu(n,p,func):
    write=sys.argv[-1]=='local';require(sys.argv[-1]in ('verify','local'),'mode')
    if write:
        with output(n,p)as d:func(d,True)
    else:
        stage(n);require(read(DIR/n/'offline_plan.json')==p,'configuration drift')
        with threadpool_limits(limits=3):func(DIR/n/'local',False)
        print(now(),n,'verified',flush=True)
