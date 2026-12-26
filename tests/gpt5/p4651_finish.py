"""Record file integrity, time bounds and no-overwrite checks for the local P4651 record."""
from p4651_panel import *
import re,datetime
def finish():
    check_write(L,30<<20)
    seal=read(L/'seal.json')
    for k,v in seal.items():
        if 'model-' not in k:assert sha(ROOT/k)==v,k
    out={}
    previous=None
    for tag in ['q1','g1']:
        d=L/tag
        for k,h in read(d/'done.json').items():assert sha(d/k)==h
        for k,h in read(d/'run.json')['scripts'].items():assert sha(Path(__file__).with_name(k))==h
        pl=read(d/'plan.json');assert pl['seal']==sha(L/'seal.json')
        lines=(d/'progress.log').read_text('utf8').strip().splitlines()
        vals=lambda key:[float(re.search(key+'=([0-9.]+)',u)[1])for u in lines]
        assert 'complete' in lines[-1]
        ts=vals('elapsed')
        if previous:assert pl['start']>previous
        previous=lines[-1][:19]
        forecast=read(L/(tag+'_forecast.json'))
        assert forecast['script']==sha(Path(__file__).with_name('p4651_transfer.py'))
        assert forecast['hash']==sha(L/(tag+'_transfer.npz'))
        actual=time.strftime('%F %T',time.localtime((d/'plantscores.npz').stat().st_mtime))
        assert actual>forecast['stamp']
        for stem in ['plant','part']:
            h=read(L/(tag+'_'+stem+'.json'))
            assert len(h['actions'])==23 and h['fdMedian']<.05 and h['restore']<.002
        out[tag]=dict(start=pl['start'],end=previous,max_gap=max(b-a for a,b in zip(ts,ts[1:])),elapsed=ts[-1],peak=max(vals('peak')),shared=max(vals('shared')),gpu=pl['gpu'],transfer_seal=forecast['stamp'],scores=actual)
    paths=[v for v in L.rglob('*')if v.is_file()and v.name!='final.json']+list(Path(__file__).parent.glob('p4651*.py'))
    out['size']=sum(v.stat().st_size for v in paths)
    print(out)
    out['files']={str(v.relative_to(ROOT)):sha(v)for v in paths}
    write(L/'final.json',out)
    print('final',sha(L/'final.json'),len(out['files']))
if __name__=='__main__':finish()
