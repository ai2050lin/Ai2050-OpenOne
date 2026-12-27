"""Recheck raw candidate scores, reciprocal operations and serialized predictions without the analysis functions."""
from p4685_panel import *
import csv
def audit(tag):
    doc=read(B/f'{tag}_test.json')
    grid=read(B/f'{tag}_metrics.json')
    dose=read(B/f'{tag}_dose.json')
    pred=np.load(B/f'{tag}_pred.npz')
    checks={}
    for name,stage,size in [('paths','',2304),('dose','i',256)]:
        root=B/(tag[0]+stage)
        z=dict(np.load(root/'arms.npz'))
        ix=range(size) if not stage else read(root/'audit.json')['indices']
        with (B/f'{tag}_{name}.csv').open(encoding='utf-8-sig')as f:csvrows=list(csv.DictReader(f))
        assert len(csvrows)==len(ix)==size
        for k,w in z.items():
            orig=goal=0
            for j,i in enumerate(ix):
                r=doc[i]
                assert r['text']==csvrows[j]['text']
                a=w[j].tolist()
                if r['group']<24:
                    orig+=a.index(max(a))==r['source']
                    goal+=a.index(max(a))==r['goal']
                val=a.pop(r['goal'])-max(a)
                assert abs(float(csvrows[j][k])-val)<1e-7
            d=dose['all'][k] if stage else grid['different']['all'][k]
            assert d['original']==orig and d['goal']==goal
        if not stage:
            rev=np.arange(2304)^np.where(np.arange(2304)<1536,2,1)
            checks['mirror']=max(float(abs(z[f'{i:03b}']-z[f'{7-i:03b}'][rev]).max())for i in range(8))
            assert checks['mirror']<.005
            for key in pred.files:
                if key=='p':continue
                total=0
                error=[]
                for r,y in zip(csvrows[:1152],pred[key]):
                    valid=set(range(11))-{int(r['source']),int(r['goal'])}
                    total+=max(sorted(valid),key=lambda j:y[j+3])==int(r['111third'])
                    error.append([abs(float(r['111'])-float(r[m])-p) for m,p in zip(['011','101','110'],y[:3])])
                assert total==grid['prediction'][key]['third']
                assert np.max(abs(np.mean(error,axis=0)-grid['prediction'][key]['mae']))<1e-7
            assert np.max(abs(pred['noGap'][:1536]-pred['noGap'][np.arange(1536)^4]))<1e-6
        else:
            a=np.load(root/'norms.npz')
            checks['orth']=float(abs(a['dot']).max())
            checks['scale']=max(float((abs(a[f'a{k}_{d}']-a['n']*(d/4)).max(1)/(np.linalg.norm(a['n'],axis=1)*(d/4))).max())
                                 for d in range(1,5) for k in [0,60,90])
            assert checks['orth']<.001 and checks['scale']<.001
    print(tag,checks)
    write(B/f'{tag}_audit.json',checks)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:audit(tag)
