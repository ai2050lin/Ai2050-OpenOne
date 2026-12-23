"""Reconstruct displayed tiles and intervention effects, verify versions and calibration."""
from p4576_analyze import *
def verify():
    check_write(R,128*2**20)
    check(ROOT75/'final.json',PARENT)
    for k,h in jsonread(ROOT75/'final.json')['files'].items():
        if k.startswith('frontend/'):check(R/'prior'/k,h)
    idx=jsonread(D76/'index.json')
    need(idx['state']=='completed' and doc['parent']==PARENT and doc['offline']and not doc['receipt'],'stage')
    check(D76.parent/'offline_plan.json',idx['plan'])
    for k,h in doc['inputs'].items():check(ROOT/k,h)
    for k,h in doc['code'].items():check(Path(__file__).with_name(k),h)
    for k,h in idx['files'].items():check(D76/k,h)
    need(sel==panel(),'selection')
    need(len({r['id']for r in plants})==N,'duplicates')
    early=np.load(A76/'edges.npz')
    data=np.fromfile(R/'atlas/tiles.bin',dtype='<f4').reshape(n,623)
    report=jsonread(A76/'report.json');board=jsonread(R/'atlas/board.json')
    need(board['summary']==report and board['withinFrame']==jsonread(A76/'transfer.json')['result'],'report')
    need(all(hashlib.sha256(row).hexdigest()==board['hashes'][i]for i,row in enumerate(data)),'row digest')
    need(np.array_equal(data[:,:64],np.sqrt(early['data']).reshape(n,-1).astype('f4')),'edge')
    need(np.array_equal(data[:,64:69],np.load(A76/'mse.npy')[:,:,0].astype('f4')),'MSE')
    pred=np.load(A76/'prediction.npy')
    pk=jsonread(A76/'prediction.json')
    check(A76/'prediction.npy',pk['pred'])
    check(Path(__file__).with_name('p4576_predict.py'),pk['code'])
    check(Path(__file__).with_name('p4576_transfer.py'),jsonread(A76/'transfer.json')['code'])
    need(pk['time']<idx['end'],'timing')
    site=np.load(D76/'site.npz')
    need(np.array_equal(data[:,69:73],site['z'].reshape(n,4)),'z')
    def ci(x,y):return gain(x.reshape(N,4).mean(1),y.reshape(N,4).mean(1))[0]
    results={}
    scores=[]
    for t,tag in enumerate(['bf','fp']):
        s=np.load(D76/(tag+'.npz'))['score'].astype('f8')
        scores.append(s[:,0])
        y=center(s-s[:,:1])
        pos=73+t*275
        need(np.array_equal(data[:,pos:pos+165],y.reshape(n,-1).astype('f4')),'logits')
        need(np.array_equal(data[:,pos+165:pos+275],pred[:,:,t].reshape(n,-1).astype('f4')),'pred')
        loss=mse(y[:,9])
        rec={}
        for key,j in [('restoreBoth',14),('injectBoth',8),('Eroll',10),('Froll',5)]:
            residual=mse(y[:,j]-y[:,9 if j<9 else 0])
            rec[key]=ci(loss,residual)
            need(abs(report[tag]['clamp'][key]['pooled']-rec[key][0])<1e-12,'clamp')
        # Locality diagnostic with known z shift, cannot be used as prior information.
        derivative=2*(y[:,1:5:2]-y[:,2:5:2])
        dz=(site['z'][:,1]-site['z'][:,0])*np.linalg.norm(site['w'],axis=-1)
        def jac(g):return ci(mse(y[:,8]),mse(y[:,8]-(g*dz[:,:,None]).sum(1)))
        rec['jacObserved']=jac(derivative)
        rec['jacPred']=jac(pred[:,-1,t])
        rec['shiftEnergy']=float(mse(y[:,8]).mean()/loss.mean())
        rec['unit']=[]
        for u in range(2):
            base=mse(derivative[:,u])
            rec['unit'].append(ci(base,mse(derivative[:,u]-pred[:,-1,t,u])))
        results[tag]=rec
    results['agreement']=int((scores[0].argmax(1)==scores[1].argmax(1)).sum())
    res=R/'analysis/diagnostic.json'
    if not res.exists():save(res,results)
    else:need(jsonread(res)==results,'diagnostic drift')
    print(results)
def finish():
    src=ROOT/'frontend/src/components/v8/colorAtlas'
    need(sha(R/'atlas/board.json')in(src/'clamp.js').read_text(encoding='utf8'),'ui')
    need(jsonread(R/'client/smoke.json')['errors']==[],'browser')
    files=[v for v in R.rglob('*')if v.is_file() and v!=R/'final.json']+list(Path(__file__).parent.glob('p4576*.*'))
    files+=list(src.glob('*.*'))+[ROOT/'frontend/electron/colorAtlas.cjs']
    out=dict(phase=4576,parent=PARENT,scope='offline local audit only',files={p.relative_to(ROOT).as_posix():sha(p)for p in sorted(files)})
    path=R/'final.json'
    if path.exists():need(out==jsonread(path),'drift')
    else:save(path,out)
    print(len(files),sum(v.stat().st_size for v in files),sha(path))
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()
