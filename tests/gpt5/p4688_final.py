"""File identity, independent checks of alias eligibility, serial GPU use and completed outputs."""
from p4688_panel import *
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
        assert a['n']==(384 if stage.endswith('t')else 1152)
        resources[stage]=dict(start=plan['start'],end=last,peakGPU=peak('peak'),peakShared=peak('shared'),peakHost=a['peakHost'],errors=a['errors'])
        print(stage,resources[stage])
    resources['placement']=[dict(layer=i,load='cpu BF16',device='cuda:0 fp32',release='meta')for i in range(40)]
    entries=read(B/'pairs.json')['strict_A_diff']
    for tag in models:
        rows=read(B/f'{tag}_test.json')
        state=np.load(B/tag[0]/'arms.npz')
        top=state['base'].argmax(1)
        def match(i,j):return all(top[n+u]==rows[i+u]['source']==rows[n+u]['source']for n in [i,i+6,j]for u in range(2))
        for i,foils in entries:
            assert rows[i]['kind']=='A' and rows[i]['goal']!=rows[i]['source']
            for j in foils:
                assert j//12!=i//12 and j%6==i%6
                assert len(rows[j]['ids'])==len(rows[i+6]['ids']) and match(i,j)
        assert len(set(i//12 for i,_ in entries))==read(B/f'{tag}_aliases.json')['strict_A_diff']['n']
        assert read(B/'review.json')[tag]['14']['pairs']>0
    for key in ['signed','reuse','boundary','prediction','identity','gain','okra']:
        Image.open(B/f'{key}.png').verify()
    p=B/'final.json'
    if '--seal'in sys.argv:
        assert not p.exists() and (B/'README.md').exists()
        write(B/'resources.json',resources)
    files=sorted([f for f in B.rglob('*') if f.is_file()and f!=p]+list((ROOT/'tests/gpt5').glob('p4688_*.py')))
    if '--seal'in sys.argv:
        write(p,dict(phase=4688,time=time.strftime('%F %T'),offline=True,n=len(files),size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if p.exists():
        doc=read(p)
        assert {f.relative_to(ROOT).as_posix()for f in files}==set(doc['files'])
        for f,h in doc['files'].items():assert sha(ROOT/f)==h,f
        print('verified',len(files),doc['size'],sha(p))
if __name__=='__main__':final()
