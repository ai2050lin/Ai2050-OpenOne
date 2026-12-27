"""Verify SHA-256 manifests and independently recount the registered competition events."""
from p4693_score import *
from PIL import Image
import re
last=''
for tag in models:
    path,doc,z,p=load_data(tag)
    plan=read(path/'plan.json')
    log=(path/'progress.log').read_text()
    assert plan['start']>last and 'complete 100/100' in log
    assert plan['seal']==sha(B/'seal.json')
    last=log.splitlines()[-1][:19]
    audit=read(path/'audit.json')
    assert max(audit['errors'].values())<.005
    assert len({r['word']for r in doc['rows']})==380
    assert doc['edges']==[[h+a,h+b]for h in range(0,760,4)for a in range(4)for b in range(4)if a!=b]
    assert (path/'lock.json').stat().st_mtime<(path/'arms.npz').stat().st_mtime
    for key in p:
        if not key.endswith('_55'):
            assert np.allclose(p[key+'_55'],np.stack([p[key][:,a]-p[key][:,b]for a in range(11)for b in range(a+1,11)],1))
    i,j=np.array(doc['edges']).T
    y=z['base'].astype(float)
    v=z['dynamic'].astype(float)
    source=y[i].argmax(1)
    donor=y[j].argmax(1)
    end=v.argmax(1)
    pred=p['natural'][i].argmax(1)
    predend=p['joint'].argmax(1)
    assert np.allclose(p['joint'],p['natural'][j]+p['epsilon'])
    gaps=np.sort(y[j],axis=1)
    weak=gaps[:,-1]-gaps[:,-2]<=1
    score=read(B/f'{tag}_score.json')
    for name,mask in [('low',weak),('all',i>=0)]:
        u=score[name]
        change=source!=end
        third=(donor!=source)&change&(donor!=end)
        predthird=(pred!=predend)&(pred!=p['donor'].argmax(1))&(predend!=p['donor'].argmax(1))
        strict=(source==pred)&(end==predend)&change
        for key,indicator in [('changes',change),('third',third),('strict',strict),('thirdTP',third&predthird),('thirdFP',~third&predthird)]:
            assert (mask&indicator).sum()==u['joint'][key]
        diff=v[mask]-y[j[mask]]-p['epsilon'][mask]
        assert np.isclose(np.mean(np.abs(diff[:,:,None]-diff[:,None,:]))*11/10,u['eps'][0])
    meta=read(B/f'{tag}_effects.json')
    for key in ['full','epsilon']:
        assert abs(sum(v[0]for v in meta[key]['equalQuartet'])-1)<1e-9
    trace=np.load(path/'writes.npy')
    assert trace.shape==(26,1140,8) and np.isfinite(trace).all()
    assert np.allclose(trace[:,:,2]*trace[:,:,0],trace[:,:,1])
    assert np.array_equal(z['focus'],np.flatnonzero(i%8<4))
    print(tag,read(path/'lock.json')['time'],last,'peak/shared MiB',*[max(map(float,re.findall(label+r'=([0-9.]+)',log)))for label in ('peak','shared')])
for key in ['map','gain','structure','prediction','weak','soil','residual']:
    with Image.open(B/f'{key}.png')as png:png.verify()
f=B/'final.json'
if '--seal'in sys.argv:
    assert not f.exists() and (B/'README.md').exists()
    files=sorted([p for p in B.rglob('*')if p.is_file()]+list((ROOT/'tests/gpt5').glob('p4693_*.py')))
    write(f,dict(phase=4693,n=len(files),time=time.strftime('%F %T'),offline=True,size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
if f.exists():
    doc=read(f)
    assert all(sha(ROOT/k)==h for k,h in doc['files'].items())
    print(doc['n'],doc['size'],sha(f))
