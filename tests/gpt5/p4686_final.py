"""Check phase data without rerunning either model."""
from p4686_panel import *
from PIL import Image
import re,csv
def main():
    for lock in ['seal','predict_lock','retry','split_lock']:old.verify(B/f'{lock}.json')
    stamp=''
    resource={}
    for stage in ['failed_qt','qt','q','gt','g','qs','gs']:
        root=B/stage
        tag='glm' if stage.startswith('g')else 'qwen'
        log=(root/'progress.log').read_text()
        plan=read(root/'plan.json')
        assert plan['seal']==sha(B/'seal.json')and plan['offline'] and plan['tag']==tag and plan['start']>=stamp
        stamp=log.strip().splitlines()[-1][:19]
        def peak(k):return max(float(x) for x in re.findall(k+r'=([0-9.]+)',log))
        resource[stage]=dict(start=plan['start'],lastLog=stamp,allocatedPeakMiB=peak('peak'),sharedPeakMiB=peak('shared'))
        if stage=='failed_qt':
            for name,(size,a,b)in read(root/'duplicates.json').items():
                assert a==b==sha(B/'qt'/name)
            continue
        assert 'complete 100/100'in log
        for name,h in read(root/'done.json').items():assert sha(root/name)==h
        a=read(root/'audit.json')
        assert a['n']==(256 if stage.endswith('t')else 384)
        resource[stage]['peakHost']=a['peakHost']
        for k,v in a['errors'].items():assert v<(.001 if k in ['scale','orth','projection']else .005)
        print(stage,max(a['errors'].values()),resource[stage],flush=True)
    resource['placement']=[dict(block=i,load='cpu BF16',compute='cuda:0 fp32',release='meta') for i in range(40)]
    with (B/'aligned.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    assert len(rows)==384
    joint=read(B/'joint.json')
    for i in range(4):
        assert sum(v['dual']=='True'and int(v['frame'])==i for v in rows)==2*joint['byFrame'][i]
    for name in ['geometry','rotation','prediction','behavior','split']:Image.open(B/f'{name}.png').verify()
    dest=B/'final.json'
    if '--seal'in sys.argv:
        assert not dest.exists() and (B/'README.md').exists()
        write(B/'resources.json',resource)
    files=sorted([p for p in B.rglob('*') if p.is_file() and p!=dest]+list((ROOT/'tests/gpt5').glob('p4686_*.py')))
    if '--seal'in sys.argv:
        write(dest,dict(phase=4686,offline=True,time=time.strftime('%F %T'),n=len(files),size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
    if dest.exists():
        summary=read(dest)
        assert set(summary['files'])=={p.relative_to(ROOT).as_posix()for p in files}
        for p,h in summary['files'].items():assert sha(ROOT/p)==h
        print('verified',len(files),summary['size'],sha(dest))
if __name__=='__main__':main()
