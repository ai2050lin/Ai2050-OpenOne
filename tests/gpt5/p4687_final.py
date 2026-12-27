"""Validate stage order, source identities, snapshots, scores and figures before local sealing."""
from p4687_panel import *
from PIL import Image
import re
def main():
    for key in ['seal','predict_lock','split_lock']:old.verify(B/f'{key}.json')
    last=''
    resources={}
    for stage in ['qt','q','gt','g','qs','gs']:
        path=B/stage
        plan=read(path/'plan.json')
        log=(path/'progress.log').read_text()
        assert plan['start']>=last and plan['offline'] and plan['tag'][0]==stage[0] and plan['seal']==sha(B/'seal.json')
        assert 'complete 100/100'in log
        last=log.splitlines()[-1][:19]
        for f,h in read(path/'done.json').items():assert sha(path/f)==h
        a=read(path/'audit.json')
        assert max(a['errors'].values())<.005
        def peak(k):return max(float(x)for x in re.findall(k+r'=([0-9.]+)',log))
        resources[stage]=dict(start=plan['start'],complete=last,peakMiB=peak('peak'),sharedMiB=peak('shared'),peakHost=a['peakHost'],error=max(a['errors'].values()))
        print(stage,resources[stage])
    resources['placement']=[dict(block=i,load='cpu BF16',compute='cuda:0 float32',release='meta')for i in range(40)]
    for tag in models:
        ref=read(B/'recheck.json')[tag]
        assert sha(P/f'p4609/{tag}.json')==ref['scoreSource']
        split=np.load(B/(tag[0]+'s')/'split.npz')
        raw=np.load(B/tag[0]/'arms.npz')
        keep=raw['rec']!=raw['donor']
        assert np.array_equal(split['rec'],raw['rec'][keep])
        for k in range(4):
            for o in '01':
                label=f'{k:02b}'
                assert np.max(abs(raw[label+'0'+o][keep]-split[label+label+o]))<.005
        assert all(np.isfinite(split[k]).all()for k in split)
    for name in ['okra','map','alias','prediction','coverage']:Image.open(B/(name+'.png')).verify()
    dest=B/'final.json'
    if '--seal'in sys.argv:
        assert not dest.exists()and (B/'README.md').exists()
        write(B/'resources.json',resources)
    files=sorted([p for p in B.rglob('*')if p.is_file()and p!=dest]+list((ROOT/'tests/gpt5').glob('p4687_*.py')))
    if '--seal'in sys.argv:
        write(dest,dict(phase=4687,offline=True,time=time.strftime('%F %T'),n=len(files),size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
    if dest.exists():
        doc=read(dest)
        assert set(doc['files'])=={p.relative_to(ROOT).as_posix()for p in files}
        for p,h in doc['files'].items():assert sha(ROOT/p)==h
        print('verified',len(files),doc['size'],sha(dest))
if __name__=='__main__':main()
