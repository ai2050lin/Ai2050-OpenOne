"""Recompute four supplemental branches only; preserve original failed assignments."""
from p4680_transfer import *
def correct():
    old.verify(B/'extra_lock.json')
    assert not (B/'repair_lock.json').exists()
    original=read(B/'extra.json')
    revised={}
    for tag in models:
        rows=read(B/f'{tag}_test.json')['rows']
        coll=[]
        def roles(i):
            r=rows[i]
            return (r['inside'],r['outer']) if r['inner'] else (r['outer'],r['inside'])
        for i,donors in enumerate(original[tag]):
            if donors is None:
                coll.append(None)
                continue
            fixed=[j//64*64+rows[j]['b']*16+rows[j]['a']*4+j%4 for j in donors]
            for k in (0,2):
                a,b=map(roles,fixed[k:k+2])
                assert a[0]==b[0] and a[1]==roles(i)[1] and b[1] not in roles(i)
                assert a[0] not in roles(i)
            coll.append(fixed)
        revised[tag]=coll
    write(B/'revised.json',revised)
    files=[Path(__file__),B/'extra_lock.json',B/'repair.md',B/'revised.json']
    write(B/'repair_lock.json',{str(p.relative_to(ROOT)):sha(p) for p in files})

@t.no_grad()
def replay_extra():
    s.init_scores()
    path=runner.verify(s.tag[0])
    mapping=read(B/'revised.json')[s.tag]
    ix=np.array([i for i,v in enumerate(mapping) if v is not None])
    donors=np.array([mapping[i] for i in ix])
    rows=read(B/f'{s.tag}_test.json')['rows']
    run=Run.__new__(Run)
    run.x,run.p=runner.inputs([rows[i]['ids'] for i in ix])
    run.j=ar(len(ix))
    run.rot=tuple(v[0,run.p][:,None] for v in s.rot)
    run.mask=ar(s.W)[None,:]<=run.p[:,None]
    run.d=gpu(np.load(U/(s.tag[0]+'t')/'operations.npz')['direct'])
    h=gpu(np.load(path/'last.npy',mmap_mode='r')[28,:len(mapping)].copy())
    residual=h[ar(len(h))^1]-h
    shared=run.project(residual)
    residual=residual-shared
    wanted=gpu(ix)
    base=h[wanted]+shared[wanted]
    arms={'base':h[wanted],'A':base}
    for key,j in zip(('equal1','other1','equal2','other2'),donors.T):
        arms[key]=base+F.normalize(residual[gpu(j.copy())])*residual[wanted].norm(dim=1,keepdim=True)
    errors={}
    peak=0
    s.log('revised rows',1)
    for k in range(40):
        if k<28:
            s.fwd(run.x,k,40)
        else:
            if k==28:errors['hs28']=float((run.x[run.j,run.p]-arms['base']).abs().max())
            with s.layers(k) as (block,):
                mems=[]
                for x in run.x.split(40):
                    cache=Cache()
                    x.copy_(block(x,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                    mems.append(cache.full)
                run.kv=tuple(t.cat(v) for v in zip(*mems))
                arms={a:run.advance(block,x) for a,x in arms.items()}
        peak=max(peak,psutil.Process().memory_info().peak_wset)
        s.log('B'+str(k),2+int(94*(k+1)/40))
    outputs={k:array(last_score(v)) for k,v in arms.items()}
    original=np.load(path/'arms.npz')
    for k in ['A','base']:errors[k]=float(abs(original[k][ix]-outputs[k]).max())
    write(s.out/'audit.json',dict(n=len(ix),errors=errors,peak_host=peak,source=sha(path/'done.json'),lock=sha(B/'repair_lock.json')))
    assert max(errors.values())<.005 and all(np.isfinite(v).all() for v in outputs.values())
    np.savez(s.out/'revised.npz',**outputs,ix=ix,donors=donors)
    print(errors,flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:correct()
    else:
        runner.B=B
        for f in ['seal','extra_lock','repair_lock']:old.verify(B/f'{f}.json')
        runner.start(replay_extra)
