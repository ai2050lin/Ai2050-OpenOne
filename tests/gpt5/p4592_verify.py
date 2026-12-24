"""Read-only checks of P4592. Use 'final' once to lock the offline manifest."""
from p4592_audit import *
from p4592_third_seal import third_mat,blind
def verify():
    finalize='final' in sys.argv
    if finalize:sys.argv.remove('final')
    audit()
    stats={};stages={};last=''
    for name in ['dev1','test1','anchor1','rest1','third1','last1']:
        d=verify92(name);index=jsonread(d/'index.json')
        need(index['start']>last,'order');last=index['end']
        q=np.load(d/'cases.npy');s=np.load(d/'scores.npz')
        sel=(q[:,3:5]==0).all(1)
        rr=float(abs(s['y'][sel]-s['full'][q[sel,5]]).max());error=float(s['dose'][:,:,3].max())
        need(rr<.0002 and error<.001 and np.isfinite(s['y']).all(),'raw')
        stages[name]=sha(d/'index.json')
        stats[name]=[len(q),rr,error]
    check(D/'thirdSeal.json',jsonread(D/'last1/offline_plan.json')['design']['seal'])
    t=jsonread(D/'thirdSeal.json')
    check(D/'thirdPred.npz',t['pred'])
    need(t['time']<jsonread(D/'last1/local/index.json')['start'],'timing')
    a,x=third_mat('third1');y,_=third_mat('last1')
    preds,_=blind(a,x,cent(tables('dev')[0]))
    rep=jsonread(D/'thirdResults.json')
    for k,p in preds.items():
        need(np.max(abs(p-np.load(D/'thirdPred.npz')[k]))<1.e-9,'pred')
        for tag,sl in [('dev',slice(None,48)),('held',slice(48,None))]:
            ref=y[sl,3:,3:];e=ref-p[sl]
            m=rep[tag]['methods'][k]
            need(abs(m['total']-(e*e).mean())<1e-9 and abs(m['inter']-(dc(e)**2).mean())<1e-9 and m['correct']==(ref.argmax(-1)==p[sl].argmax(-1)).sum(),'third scores')
    check(D/'robust.md',jsonread(D/'robust.json')['protocol'])
    for tag in ['second','third']:
        s=jsonread(D/'robust.json')[tag]
        need(s['total']['linear'][0]<s['total']['low'][0],'alternative')
    for f in ['anchorPanel','thirdPanel']:
        for i,r in enumerate(jsonread(D/(f+'.json'))['rows']):
            j=[2,3,0,1,4,5][i%6] if f=='anchorPanel' else (i+4)%6
            alt=jsonread(D/'panel.json')['rows'][156+i//6*6+j]
            need(r['id']==alt['id']and r['ids'][5:-7]==alt['ids'][5:-7],'name')
    need(sum(v[0]for v in stats.values())==13796,'runs')
    files=[*Path(__file__).parent.glob('p4592_*.py'),*[q for q in D.rglob('*')if q.is_file()and q.name!='final.json']]
    manifest={q.resolve().relative_to(ROOT).as_posix():sha(q)for q in sorted(files)}
    print(stats,len(files),sum(q.stat().st_size for q in files))
    if finalize:
        path=D/'final.json'
        if not path.exists():
            need((D/'README.md').exists(),'report')
            save(path,dict(phase=4592,offline=True,official=False,time=clock(),stages=stages,statistics=stats,files=manifest))
        data=jsonread(path)
        need(data['files']==manifest and data['statistics']==stats and data['stages']==stages,'manifest')
        print(sha(path))
if __name__=='__main__':verify()
