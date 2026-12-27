"""Read-only independent reconstruction from directed outputs unless --seal is specified."""
from p4694_score import *
from PIL import Image
import re
last=''
for m in models:
    path=B/m[0]
    doc,z,p,l=load(m)
    plan=read(path/'plan.json')
    log=(path/'progress.log').read_text()
    assert plan['start']>last and 'complete 100/100'in log and plan['seal']==sha(B/'seal.json')
    assert max(read(path/'audit.json')['errors'].values())<.005
    last=log.splitlines()[-1][:19]
    assert (path/'lock.json').stat().st_mtime<(path/'arms.npz').stat().st_mtime
    words={r['word'] for r in doc['rows']}
    assert len(words)==472 and not words.intersection(r['word']for r in read(train/f'{m}.json')['rows'])
    assert not words.intersection(r['word']for splitname in ['new','known'] for r in read(prior/f'{m}_{splitname}.json'))
    i,j=np.array(doc['edges']).T
    assert np.array_equal(z['focus'],np.flatnonzero(i%8<4))
    assert np.all(i//4==j//4) and np.all(i!=j) and len(set(zip(i,j)))==2832
    assert l['lens'].shape==(26,2,2832,11) and np.allclose(l['lens'][-1,1],z['dynamic'])
    assert l['state'].shape==(26,4,1416,2) and np.isfinite(l['state']).all()
    for k,x in p.items():
        if not k.endswith('_55'):assert np.allclose(p[k+'_55'],margins(x))
    stat=read(B/f'{m}_score.json')
    eff=read(B/f'{m}_mechanism.json')
    A=z['base'].astype(float)
    u,v,w=A[i].argmax(1),A[j].argmax(1),z['dynamic'].argmax(1)
    a,b,c=p['natural'][i].argmax(1),p['natural'][j].argmax(1),p['joint'].argmax(1)
    gaps=np.sort(A[j],axis=1)
    for k,mask in [('low',gaps[:,-1]-gaps[:,-2]<=1),('all',i>=0)]:
        d=stat[k]['joint']
        third=(u!=v)&(w!=u)&(w!=v)
        guess=(a!=b)&(c!=a)&(c!=b)
        for item,event in [('third',third),('strict',(u!=w)&(a==u)&(c==w)),('changes',u!=w),('thirdTP',third&guess),('thirdFP',~third&guess),('thirdExact',third&(a==u)&(b==v)&(c==w))]:
            assert (mask&event).sum()==d[item]
    lookup={key:h for h,key in enumerate(zip(i,j))}
    grid=[]
    for offset in range(0,944,4):
        for a,b in combinations(range(offset,offset+4),2):
            c,d=sorted(set(range(offset,offset+4))-{a,b})
            grid.append([lookup[a,c],lookup[a,d],lookup[b,c],lookup[b,d]])
    def diff(x):
        y=np.einsum('abc,b->ac',x.astype(float),np.array([1.,-1.,-1.,1.]))
        return y-y.mean(1,keepdims=True)
    ref=diff(z['dynamic'][grid])
    assert np.allclose(ref,contrast(center(z['dynamic']),cells(236)))
    for k in ['cut19','cut25','cut31','cut35']:
        r=1-np.sum((ref-diff(z[k][grid]))**2)/np.sum(ref**2)
        assert abs(r-eff[k]['all']['recovery'][0])<1e-8
    own,swap=[diff(z[k].reshape(-1,4,11))for k in ['own','cross']]
    y=ref.reshape(118,12,11)[:,:6].reshape(-1,11)
    assert abs((swap*y).sum()/(y*y).sum()-eff['projectionDiff'][0])<1e-8
    print(m,last,*[max(map(float,re.findall(k+r'=([0-9.]+)',log)))for k in ('peak','shared')])
for k in ['case','cut','factor','layers','weak','prediction']:
    with Image.open(B/f'{k}.png')as image:image.verify()
f=B/'final.json'
if '--seal' in sys.argv:
    assert not f.exists() and (B/'README.md').exists()
    files=sorted([p for p in B.rglob('*')if p.is_file()]+list((ROOT/'tests/gpt5').glob('p4694_*.py')))
    write(f,dict(phase=4694,n=len(files),time=time.strftime('%F %T'),offline=True,size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
if f.exists():
    doc=read(f)
    assert all(sha(ROOT/k)==h for k,h in doc['files'].items())
    print(doc['n'],doc['size'],sha(f))
