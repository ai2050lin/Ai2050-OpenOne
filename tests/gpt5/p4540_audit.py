"""Same-host audit: inventory + original activation alignment, direct arm replay, independent arithmetic."""
from p4540_pairs import *
from p4540_quantify import sameDose
from p4540_mean import mean40
import p4540_check as checked
def readcsv(k):
    with k.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def verify40():
    print(now(),'verify',flush=True)
    require(sha(OUT)==PARENT and sha(HERE/'p4540_check.py')==read(R/'advance.json')['code'],'identity')
    runs={}
    for key in ['pilot','eval','literal','equal']:
        root=R/key;d=root/'local';ix=read(d/'index.json');p=read(root/'offline_plan.json');v=read(d/'runtime.json')
        require(ix['state']=='completed'and ix['plan']==sha(root/'offline_plan.json')==v['plan']and v['offline']and v['receipt'] is None,'state')
        require(not check_provenance(ix) and p['provenance']==ix['provenance'],'prov')
        require({x.name:sha(x)for x in d.iterdir()if x.name!='index.json'}==ix['files'],'index')
        if key in ('literal','equal'):
            require(p['parent']==runs['eval']['index']and sha(HERE/('p4540_'+key+'.py'))==p['code' if key=='literal' else 'script'],'direct paths')
        else:require(p['snapshot']==read(OUT)['plan']['snapshot'],'snapshots')
        runs[key]=dict(index=sha(d/'index.json'),plan=ix['plan'],start=ix['start'],end=ix['end'])
    print(now(),'rebuild and compare',flush=True)
    checked.prep('pilot')
    for key in ['pilot','eval']:stats40(key,False)
    run40(False);mean40(False)
    X=getdata('eval');sameDose(X,'equal',False)
    print(now(),'independent identities',flush=True)
    # Literal reconstructed prompt state and token as measured in a separate GPU process.
    path=R/'literal/local';sample=read(path.parent/'offline_plan.json')['sample'];cont=np.load(path/'continuation.npz')
    idx,arm=zip(*sample);which=np.array([ARMS.index(a)for a in arm])
    main=np.load(R/'eval/local/h40.npy',mmap_mode='r')
    require(np.array_equal(main[list(idx),which],cont['original']),'independent replay')
    pilot=np.load(R/'pilot/local/h40.npy',mmap_mode='r');cmp=[k for k in range(32) if k not in (16,17,21,22)]
    require(np.array_equal(pilot[:12,cmp],main[:12,cmp]),'example stability')
    for run in ['pilot','eval']:
        raw=np.load(R/run/'local/h40.npy',mmap_mode='r')
        require(np.array_equal(raw[:,0],raw[:,18])and np.array_equal(raw[:,0],raw[:,31]),'reinsertion')
    require(np.array_equal(np.load(R/'equal/local/output.npz')['h40'][:,:2],main[same(X),:2]),'equal replay')
    bi=readcsv(R/'pairs/bidirectional.csv')
    require(len(bi)==1432 and sum(x['both']=='True'for x in bi)==read(R/'pairs/summary.json')['bothInSlice'],'counterfactual')
    # Unique highest score independently by sorting, hand-count McNemar cells, literal selectors.
    j=X['meta']['primary'];y=X['meta']['gold'][j]
    a=X['L'][j];ordered=np.argsort(a,axis=2);sortedScores=np.sort(a,axis=2)
    predicted=np.where(sortedScores[:,:,-1]>sortedScores[:,:,-2],ordered[:,:,-1],-1)
    require(np.array_equal(predicted,X['win'][j]),'chosen')
    v=readcsv(R/'eval/analysis/effects.csv')
    for row in v:
        if row['scope']!='primary':continue
        old=predicted[:,0]==y;new=predicted[:,ARMS.index(row['arm'])]==y
        t=np.bincount(2*old.astype(int)+new.astype(int),minlength=4)
        require(t[2]==int(row['loss']) and t[1]==int(row['gain']) and new.sum()==int(row['after']),'paired')
    # Convert archived BF16 words directly and recompute both frozen y probes.
    J=X['detail'];z=(J['jasmine_h34'].astype(np.uint32)<<16).view(np.float32).astype(float)
    w=np.load(BASE/'p4529/selectors/local/panel.npz')['answer34_W'][[61,62]]
    projected=(z@w.T)/np.linalg.norm(z,axis=2,keepdims=True)
    error=float(abs(projected-J['selector']).max())
    require(error<1.e-8 and np.array_equal(z[:,0],z[:,8]) and np.array_equal(z[:,1],z[:,25]),'B34 timing')
    def inv():
        return {x.relative_to(R).as_posix():sha(x)for x in sorted(R.rglob('*'))if x.is_file()and x!=R/'audit.json'and '/local/'not in x.as_posix()}
    payload=dict(phase=4540,provenance=X['p']['provenance'],parent=PARENT,receipt=None,offline=True,
        runs=runs,code={x.name:sha(x)for x in sorted(HERE.glob('p4540_*.py'))},artifacts=inv(),
        fullSequence=len(idx),selectorError=error,unchangedExamples=12*len(cmp),runLimit='Same host exposed causal diagnostics. No persistent edits or new holdout.')
    dst=R/'audit.json'
    if dst.exists():require(payload==read(dst),'audit drift')
    else:save(dst,payload)
    items=[x for x in R.rglob('*')if x.is_file()]
    print(now(),sha(dst),len(items),sum(x.stat().st_size for x in items),error,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):verify40()
