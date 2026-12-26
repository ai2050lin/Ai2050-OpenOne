"""Replay exact updated parameters from selected training positions; no query-dependent intervention."""
from p4651_run import *
from p4651_audit import f as score_np
from p4651_transfer import ci
def cpu(tag):
    check_write(L,100<<20)
    p=L/tag;w=np.load(p/'plantsteps.npz')
    size=w['uj'].shape[1]//2
    d=np.load(p/'plantgrad.npz')
    rows=read(L/('qwen.json' if tag[0]=='q' else 'glm.json'))[:64]
    t0=Tokenizer.from_file(str((Q if tag[0]=='q' else G)/'tokenizer.json'))
    b=np.zeros((64,3,size),bool);shared=np.zeros(d['ids'].shape,bool);overlap=[]
    for j,v in enumerate(rows):
        a=v['rows'][0];l,r=a['start'],a['end']
        first=t0.decode(a['ids'][l:r]).split()[0]
        sg=t0.encode(first,add_special_tokens=False).ids
        assert sg==a['ids'][l:l+len(sg)] and l+len(sg)<r
        b[j,0,l:l+len(sg)]=1;b[j,1,l+len(sg):r]=1
        shared[j]=np.isin(d['ids'][j],sg)
        if set(sg)&set(a['ids'][l+len(sg):r]):overlap.append(j)
    b[:,2]=~b[:,:2].any(1)
    return rows,w,b,shared,overlap
@t.no_grad()
def run():
    s.init_scores()
    tag=s.tag[0]+'1'
    p=L/tag
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    assert sha(Path(__file__).with_name('p4651_run.py'))==read(p/'run.json')['scripts']['p4651_run.py']
    rows,w,b,shared,overlap=cpu(tag)
    write(s.out/'control.json',dict(source=sha(Path(__file__)),protocol=sha(L/'source-control.md'),base=sha(p/'done.json'),shared_in_both=overlap))
    rr=[r for v in rows for r in v['rows']]
    x,last=old.inputs([r['ids'] for r in rr])
    g=np.load(p/'plantgrad.npz')
    mp=t.tensor(g['pos'].reshape(len(x),-1)[:,:,None]==np.repeat(g['ids'],6,axis=0)[:,None,:],device=C).float()
    c=x,last,None,mp,None
    e=t.tensor(w['e1'],device=C)
    u=t.tensor(w['uj'][:,:s.W],device=C)
    d=t.tensor(w['dj'][:,:s.W],device=C)
    data={'replay':(e,u,d)}
    sums=0;sumd=0
    for k,(label,sel) in enumerate([('genus',shared),('epithet',~shared),('frame',shared&False)]):
        part=e*t.tensor(sel,device=C)[:,:,None]
        delta=d*t.tensor(b[:,k],device=C)[:,:,None]
        sums=sums+part;sumd=sumd+delta
        data[label]=(part,u,delta)
        if k!=2:
            assert (norm(part)>0).all() and (gram(u,delta)>0).all()
            data[label+'Eq']=(mul(unit(part),norm(e)),u,mul(delta,gram(u,d)/gram(u,delta)))
    assert t.equal(sums,e) and t.equal(sumd,d)
    norms=t.stack([t.stack([norm(r),gram(m,q)],1)for r,m,q in data.values()])
    assert (norms[[2,4]]-norms[0]).abs().max()<1e-5
    scores=runeval(c,data,1,99)
    ref=np.load(p/'plantscores.npz')['scores'][3]
    err=abs(ref-scores[0]).max()
    print('replay',err,flush=True)
    assert err<.002 and np.isfinite(scores).all()
    np.savez(s.out/'control.npz',scores=scores,norms=norms.cpu().numpy(),names=list(data),replay=err)
def summary(tag):
    src=L/(tag+'1');p=L/(tag+'2')
    v=np.load(p/'control.npz')
    target=np.load(src/'plantsteps.npz')['targets']
    base=np.load(src/'plantscores.npz')['scores'][0].astype('d')
    summary={};diff={}
    for name,y,size in zip(v['names'],v['scores'],v['norms']):
        shift=score_np(y.astype('d'),target)-score_np(base,target)
        val=shift[:,0]-shift[:,4];diff[name]=val
        summary[name]=dict(norm=size.mean(0).tolist(),teach=ci(shift[:,0]),other=ci(shift[:,4]),difference=ci(val),aliasDifference=ci(shift[:,2]-shift[:,5]),hits=(y.argmax(-1)==target[:,None]).sum(0).tolist(),changed=(y.argmax(-1)!=base.argmax(-1)).sum(0).tolist())
        print(name,summary[name]['teach'][0],summary[name]['other'][0],summary[name]['difference'],summary[name]['hits'])
    summary['EqAdvantage']=ci(diff['epithetEq']-diff['genusEq'])
    summary['replayError']=float(v['replay'])
    write(L/(tag+'2_summary.json'),summary)
if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2])
    else:
        old.B=L
        for k,h in read(L/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==h
        log=s.log
        def monitor(msg,pct):log(msg+' rss/free/commit='+str(mem()),pct)
        s.log=monitor
        old.start(run)
