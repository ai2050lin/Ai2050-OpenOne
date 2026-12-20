"""P4518. Disentangle natural incoming writes, held-family predictions and local address overlap."""
from p4517_added import *
BASE18=BASE17.parent/'p4518'
S18=BASE18/'sources';F18=BASE18/'forecast';N18=BASE18/'neighbors'
P17HASH='f2d40fda14f26b3778a6ed2b1591863c93014436e0323200d4e2a49580641b8d'
SPEC18=dict(scope='CPU only, local reuse Qwen3-14B P4517. Reconstruct raw B34 up rows through B28-30 O and B31-33 down. No new subjects. Disk 2 GiB, RAM 5 GiB, 900s/stage. One illustrative case Cornus mas, post hoc.',
 selection='Prior exposed B34 9998/7339. Rank 2 of 120 heads by squared direct projected difference, 128 of 17408 products per layer by squared difference times projected weight norm. Both scientific layouts, equal genus weights in 18 discovery families by salted hash, other 38 families for evaluation. Same budget static, activation energy times output norm, seed 4518 random, previously selected B28H6 and B30H5. Fixed controls 8362/15391. No selection by new output.',
 prediction='Compare source-only direct writes to B34 up changes and 11 centered logsumexp color shifts (also nine excluding white/yellow), no future RMS or measured gate. Scientific minus genus -> opposite prompt scientific minus genus or multiword common minus last word. Compare wrong congener, dense readouts. Equal genus, held-family nonnegative scalar, 4000 family resamples conditional on chosen units and selection. Require R>.1 and lower>0 in both directions and both name systems plus gain>.05 lower>0 vs same-budget controls and incorrect congener. Output increment over hs34 lens via nested unconstrained regularized fit, same improvement gate. Under 20 genera or 10 families descriptive only. Failure stops edits.',
 neighbor='All same-genus same-reference-color unordered pairs in evaluation, also ten stable correct, and stable strict. Bidirectional local score overlap of frozen inputs. Key = scientific minus genus in source prompt, normalized by own squared length. Other layout response to both full names with self >=.5, |peer|<=.1 required simultaneously both endpoints, both layouts, both name systems. Also raw full key, uniform, matched-budget controls, dense and centered sensitivities. No output or protection claim.')
def prior18():
    check_write(BASE18,2*2**30)
    q=prior17()
    need(file_sha(BASE17/'audit.json')==P17HASH,'parent')
    ix=read(BASE17/'audit.json')
    need(all(file_sha(HERE/k)==v for k,v in ix['code'].items()),'parent code')
    for k,h in ix['stages'].items():need(check17(BASE17/k,k!='native')==h,k)
    files15(D17,['questions.json','header.json']+['b%d.npz'%l for l in range(28,34)])
    return q
def setup18():
    m,z,f,b,a,lens=layout17()
    p=read(D17/'questions.json');ix={r['j']:i for i,r in enumerate(p)}
    h=np.vectorize(ix.__getitem__)(f[:,:,[1,4]]);k=np.vectorize(ix.__getitem__)(b)
    fam=sorted({r['family'] for r in m['a']},key=lambda s:digest([4518,s]))
    train=[i for i,v in enumerate(m['a'])if v['family'] in fam[:18]]
    test=sorted(set(range(len(h)))-set(train))
    need(len(fam)==56 and len(h)==616 and len(ix)==3956,'layout')
    return m,z,f,b,lens,p,h,k,train,test
def archive18(root,**arrays):
    path=root/'local'/'panel.npz'
    if sys.argv[1]=='local':np.savez(path,**arrays)
    with np.load(path)as f:need(set(f.files)==set(arrays) and all(np.array_equal(v,f[k])for k,v in arrays.items()),'panel')
def check18(root,full=True):
    p=read(root/'offline_plan.json');d=root/'local';v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==P17HASH,'receipt')
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'code')
    if full:need(v['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan18(q,fn,spec,deps=(),extra=()):
    return dict(phase=4518,scope=MODE15,receipt=None,snapshot=q['snapshot'],design=q['design'],parent=P17HASH,
       spec=spec,inputs={r.name:check18(r) for r in deps},code={f:file_sha(HERE/f)for f in ['p4518_base.py',Path(fn).name,*extra]},
       evidence='Pre-exposed P4516 + P4517. No new entity, blind test, parameter change or causal intervention. All native indices zero-based. English flower only.')
def stage18(root,calc,spec,deps=(),extra=()):
    need(sys.argv[1:]in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior18();plan=plan18(q,calc.__code__.co_filename,spec,deps,extra)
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
    print(parent.now(),root.name,first,len(rows),len(summary),check18(root),flush=True)
