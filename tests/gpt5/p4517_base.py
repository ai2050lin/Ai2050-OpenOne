"""P4517. Only closed-world, observational flower mechanism diagnostics."""
from p4516_data import *
from p4516_matched import M16
import itertools
BASE17=ROOT16.parent/'p4517'
A17=BASE17/'matched';G17=BASE17/'native';D17=G17/'local';X17=BASE17/'scores';L17=BASE17/'account';U17=BASE17/'units'
P16HASH='250272b0f7fca91c6634c2c9b369bf995d9507e096fc73cbc42ade82ade135b7'
def prior17():
    check_write(BASE17,10*2**30)
    q=prior16()
    need(file_sha(ROOT16/'audit.json')==P16HASH,'audit')
    p=read(ROOT16/'audit.json')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items()),'code')
    for k,h in p['stages'].items():need(check16(ROOT16/k,k!='field')==h,k)
    return q
def layout17():
    m=layout16();z,full,base,alias=ledger16(m)
    need(digest([list(k)for k in m['keys']])==book(L16)['order'],'alignment')
    x=np.load(L16/'local'/'scores.npy',mmap_mode='r')
    return m,z,full,base,alias,x
def prompts17(m):
    s=read(DG/'questions.json');r=read(OD/'questions.json')
    frames=templates16(r[0]['i'],s,r)
    sources={v['text']:v for v in s+r+read(D16/'questions.json')}
    token=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));rows=[]
    for j,(name,f)in enumerate(m['keys']):
        if f not in (1,4):continue
        text=frames[f]['text'].replace(frames[f]['taxon'],name)
        v=sources[text];ids=v['ids'];pos=v['pos']
        need(ids==token.encode(text,add_special_tokens=False).ids and pos[-1]+1==len(ids) and pos[0]==v['spans']['N'][-1],'text')
        rows.append(dict(j=j,name=name,form=f,ids=ids,pos=pos,text=text,spans=v['spans']))
    return rows
def check17(root,full=True):
    p=read(root/'offline_plan.json');d=root/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==P16HASH,'receipt')
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'code')
    if full:need(v['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan17(q,fn,spec,deps=(),extra=()):
    return dict(phase=4517,scope=MODE15,receipt=None,snapshot=q['snapshot'],design=q['design'],parent=P16HASH,
       spec=spec,inputs={r.name:check17(r,r!=G17) for r in deps},code={f:file_sha(HERE/f)for f in ['p4517_base.py',Path(fn).name,*extra]},
       evidence='Pre-exposed P4516. No new entity, blind test, parameter change or causal intervention. All native indices zero-based. English flower only.')
def stage17(root,calc,spec,deps=(),extra=()):
    need(sys.argv[1:]in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior17();plan=plan17(q,calc.__code__.co_filename,spec,deps,extra)
    d,ix=begin16(root,plan,first);log=cpu_log(d)if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'reduction')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check17(root),flush=True)
def split17(q,m,z,full,base):
    w=winner15(z,q)
    g=w[base[:,0]];f=w[full[:,0]];y=m['y']
    stable=(g[:,0]>=0)&(g[:,0]==g[:,1]);yes=(f==y[:,None]).all(1);no=((f!=y[:,None])&(f>=0)).all(1)
    c=np.full(len(y),'unstable',dtype='<U16')
    for hit in [0,1]:
        i=stable&((g[:,0]==y)==hit)
        c[i]=['mixedWrong','mixedRight'][hit]
        c[i&yes]=['rescue','retain'][hit];c[i&no]=['fail','reverse'][hit]
    need(dict(Counter(c))==dict(rescue=7,reverse=7,fail=129,retain=150,unstable=244,mixedWrong=45,mixedRight=34),'coverage')
    return c,g[:,0],w
def margin17(v,y):
    x=np.array(v,dtype=float,copy=True)
    a=x[...,y].copy();x[...,y]=-np.inf
    return a-x.max(-1)
def crossing17(v):
    # Earliest index after which all remaining values are positive. -1 means never sustained.
    return int(np.where(v<=0)[0][-1]+1) if v[-1]>0 and (v<=0).any() else (0 if v[-1]>0 else -1)
