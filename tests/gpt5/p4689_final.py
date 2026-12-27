"""File identity, independent checks of alias eligibility, serial GPU use and completed outputs."""
from p4689_panel import *
from PIL import Image
import re
def final():
    old.verify(B/'seal.json')
    old.verify(B/'predict_lock.json')
    resources={}
    last=''
    for stage in ['qt','q','gt','g']:
        d=B/stage
        plan=read(d/'plan.json')
        assert plan['tag'][0]==stage[0] and plan['start']>=last and plan['offline']
        assert plan['seal']==sha(B/'seal.json')
        log=(d/'progress.log').read_text()
        assert 'complete 100/100'in log
        last=log.splitlines()[-1][:19]
        for fn,ref in read(d/'done.json').items():assert sha(d/fn)==ref
        def peak(k):return max(float(q)for q in re.findall(k+'=([0-9.]+)',log))
        a=read(d/'audit.json')
        assert max(a['errors'].values())<.005
        assert a['n']==(888 if stage.endswith('t')else 3080)
        resources[stage]=dict(start=plan['start'],end=last,peakGPU=peak('peak'),peakShared=peak('shared'),peakHost=a['peakHost'],errors=a['errors'])
        print(stage,resources[stage])
    resources['placement']=[dict(layer=i,load='cpu BF16',device='cuda:0 fp32',release='meta')for i in range(40)]
    for tag in models:
        d=B/tag[0];rows=read(B/f'{tag}_test.json')
        z=np.load(d/'arms.npz')['base']
        top=z.argmax(1)
        l=read(d/'lock.json')
        assert l['digest']==sha(d/'forecast.npz') and l['weights']==sha(d/'weights.npz')
        assert all(sha(d/f'f{k}.npy')==digest for k,digest in l['features'].items())
        assert l['train']==sha(B/(tag[0]+'t')/'done.json')
        log=(d/'progress.log').read_text()
        assert log.index(' B13 ')<log.index(' forecast-locked ')<log.index(' B14 ')
        for row in read(B/'pairs.json'):
            i,j,k=[row[x]for x in 'ijk']
            assert rows[i]['obj']==rows[j]['obj']!=rows[k]['obj']
            assert rows[i]['frame']==rows[j]['frame']==rows[k]['frame'] and len(rows[j]['ids'])==len(rows[k]['ids'])
            for a in (i,j,k):
                assert [int(top[a]),int(top[a+1])]==rows[a]['gold']==rows[i]['gold']
        q=np.load(d/'forecast.npz')
        for field in ['plant','food']:
            results=read(B/f'{tag}_{field}.json')
            idx=q[field+'_ids'];pred=q[field+'_14'][:,0]
            assert len(idx)==(2220 if field=='plant'else 384)
            for f in [1,2]:
                score=results[str(f)]
                hit=0;mae=[];count=dict(tp=0,fp=0,tn=0,fn=0)
                for k,i in enumerate(idx):
                    if rows[i]['frame']!=f:continue
                    j=i-2*f
                    assert rows[j]['frame']==0 and rows[j]['obj']==rows[i]['obj']
                    t1,t2=sorted(range(11),key=lambda a:-z[i,a])[:2]
                    hit+=int(t1==np.argmax(pred[k]))
                    mae.append(abs(float(z[i,t1])-float(z[i,t2])-pred[k,t1]+pred[k,t2]))
                    real=top[j]!=top[i]
                    est=pred[k-2*f].argmax()!=pred[k].argmax()
                    count[('t' if real==est else 'f')+('p' if est else 'n')]+=1
                assert hit==score['metrics']['14']['hits'] and abs(np.mean(mae)-score['metrics']['14']['mae'])<1e-7
                assert all(score['flips']['wording']['14'][k]==v for k,v in count.items())
    for key in ['margin','flips','identity','case']:
        Image.open(B/f'{key}.png').verify()
    p=B/'final.json'
    if '--seal'in sys.argv:
        assert not p.exists() and (B/'README.md').exists()
        write(B/'resources.json',resources)
    files=sorted([f for f in B.rglob('*') if f.is_file()and f!=p]+list((ROOT/'tests/gpt5').glob('p4689_*.py')))
    if '--seal'in sys.argv:
        write(p,dict(phase=4689,time=time.strftime('%F %T'),offline=True,n=len(files),size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if p.exists():
        doc=read(p)
        assert {f.relative_to(ROOT).as_posix()for f in files}==set(doc['files'])
        for f,h in doc['files'].items():assert sha(ROOT/f)==h,f
        print('verified',len(files),doc['size'],sha(p))
if __name__=='__main__':final()
