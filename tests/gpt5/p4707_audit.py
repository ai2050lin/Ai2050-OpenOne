"""Same-node independent arithmetic checks. No new forwards."""
from p4707_math import *
from itertools import combinations
def verify_files(f,manifest):
    for name,v in read(f/manifest).items():assert sha(f/name)==v,name

def slopes(z):
    # Rebuild with all 55 pairwise gaps rather than centering.
    edges=np.array([np.eye(11)[i]-np.eye(11)[j]for i,j in combinations(range(11),2)])
    mat=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/4
    a,b=[(z[m+'p'].astype(float)@edges.T-z[m+'m'].astype(float)@edges.T)/.2 for m in 'AB']
    d=z['goal'].astype(float)@edges.T-z['base'].astype(float)@edges.T
    out=[]
    for i in range(len(a)):
        if i&2:continue
        m=mat@np.stack([a[i],b[i],b[i^2],a[i^2]])
        diff=(d[i]+d[i^2])/2
        proj=m[:2]@diff/(11+diff@diff)
        full=m@edges/11
        out.append(np.r_[full[:2].ravel(),proj,full[2:].ravel(),diff@edges/11])
    return np.array(out)
def verify(tag,strict=True):
    f=R/tag[0]
    verify_files(f,'done.json');verify_files(f,'forecast.json')
    assert (f/'plan.json').stat().st_mtime < (f/'forecast.json').stat().st_mtime < (f/'endpoints.npz').stat().st_mtime
    assert max(read(f/'audit.json').values())<.005
    doc=read(R/f'{tag}.json')
    assert doc==make(tag,read(R/'groups.json'))
    tr=slopes(np.load(prev06/tag[0]/'test.npz'));ts=slopes(np.load(f/'dynamic.npz'))
    err=float(np.max(abs(ts-effects(np.load(f/'dynamic.npz')))))
    rows=doc['dyn']+doc['binary']
    ix=np.array([i for i in range(len(rows))if i%4<2])
    sign=np.array([2*int(rows[i]['chosen'])-1 for i in ix])
    frame=np.array([rows[i]['frame']for i in ix])
    template=np.stack([tr[frame[:256]==u].mean(0)for u in frame])
    saved=np.load(f/'pred.npz')
    for l in [0,8,14]:
        x=np.load(f/f'features{l}.npy').astype(float)
        def norm(g):return g/max(1.e-6,g.trace()/256)
        def part(g):return g[ix[:256],:][:,ix]
        name=norm(part(x[:4].sum(0)/4))+norm(part(x[11:].sum(0)/2))
        z=x[4:11].mean(0)
        av=(z+z[np.arange(512)^2])/2
        av=part(av+av[:,np.arange(768)^2])/2
        diff=z-z[np.arange(512)^2]
        delta=norm(part(diff-diff[:,np.arange(768)^2]))
        def fit(g):
            mat=np.ones((257,257));mat[0,0]=0
            mat[1:,1:]=g[:,:256]+.05*np.eye(256)
            w=np.linalg.solve(mat,np.vstack((np.zeros((1,57)),tr-template[:256])))
            return template[256:]+w[0]+g[:,256:].T@w[1:]
        def oriented(v):return fit(v+.5*(norm(av)+delta)+.25*(norm(v*av)+norm(v*delta)))
        pred=oriented(name*sign[:256,None]*sign)
        pred[:,22:24]=oriented(name)[:,22:24]
        err=max(err,float(abs(pred-saved['h'+str(l)]).max()),float(abs(fit(av+av**2+delta)-saved['plain'+str(l)]).max()))
    stats=read(R/f'{tag}_stats.json')
    for name,sl in ranges.items():
        for key in saved.files:
            score=1-np.sum((ts[:,sl]-saved[key][:,sl])**2)/np.sum((ts[:,sl]-tr[:,sl].mean(0))**2)
            err=max(err,abs(float(score)-stats['pred'][name]['R'][key][0]))
    z=dict(np.load(f/'endpoints.npz'))
    cal=np.load(f/'cal.npy').argmax(1)
    count=0
    for l in ['8','14']:
        for tri in [False,True]:
            probe=np.load(f/(('three' if tri else 'binary')+l+'.npz'))
            w=probe['basis']
            err=max(err,float(abs(w.T@w-np.eye(w.shape[1])).max()),float(abs(probe['a']@(w.T@probe['w'])-probe['score']).max()))
            for name in (['near','null','exact','letters']if tri else ['binary']):
                margins=[];hits=[];acc=[]
                for j,row in enumerate(doc['three' if tri else 'binary']):
                    if row.get('mode','binary')!=name:continue
                    i=j+256*int(tri);g=3*row['g']
                    acc.append(probe['score'][j].argmax()==row['slot'])
                    targets=[cal[g+k]for k in row['order']]if tri else [cal[g],cal[g+2]]
                    if len(set(targets))==1:continue
                    a=targets.pop(row['slot']if tri else int(not row['chosen']))
                    m=np.stack([z['base' if arm=='base'else l+arm][i] for arm in ['base']+ARMS])
                    for t,buf in [(m.astype(float),margins),(np.eye(11)[m.argmax(1)],hits)]:
                        buf.append(np.mean([t[:,a]-t[:,b]for b in targets],axis=0))
                ref=stats[l][str(tri)][name]
                assert len(hits)==ref['nValid']
                err=max(err,abs(float(np.mean(acc))-ref['decode']['score'][0]))
                for kind,v in [('margin',margins),('hit',hits)]:
                    for index,k in enumerate(['base']+ARMS):
                        err=max(err,abs(float(np.mean(v,0)[index])-ref[kind][k][0]));count+=1
    if strict:
        q=R/('strict_'+tag[0]);verify_files(q,'done.json')
        assert max(read(q/'audit.json').values())<.005
        assert len(np.load(q/'strict.npz')['ids'])==544
    assert err<1.e-4,err
    print(tag,'OK',err,count)
    return dict(maxError=err,endpointMeans=count,checkStrict=strict)
if __name__=='__main__':
    for p in ['seal','analysis','null_code','null_lock']:old.verify(R/(p+'.json'))
    if sys.argv[1:]:
        for tag in sys.argv[1:]:verify(tag,False)
    else:
        result={tag:verify(tag)for tag in MODELS}
        if not (R/'final.json').exists():write(R/'recheck.json',result)
        else:old.verify(R/'final.json')
