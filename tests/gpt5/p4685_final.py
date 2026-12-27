"""Verify phase locks and timing. Use --seal only after freezing the written report."""
from p4685_panel import *
from PIL import Image
import csv
def main():
    for name in ['seal','forecast_lock','dose_lock','extra_lock','retry']:old.verify(B/(name+'.json'))
    files=[]
    stamp=''
    for stage,n in [('qt',768),('q',2304),('qi',256),('gt',768),('g',2304),('gi',256),('qc',768),('gc',768)]:
        tag='qwen'if stage.startswith('q')else 'glm'
        d=B/stage
        plan=read(d/'plan.json')
        assert plan['tag']==tag and plan['offline'] and plan['seal']==sha(B/'seal.json')
        assert plan['start']>=stamp
        end=(d/'progress.log').read_text().splitlines()[-1]
        stamp=end[:19]
        assert 'complete 100/100' in end
        audit=read(d/'audit.json')
        assert audit['n']==n and max(audit['errors'].values())<.005
        if stage[-1] in 'qgc':
            key='extrapred'if stage[-1]=='c'else 'pred'
            f=B/(tag+'_'+key+('.npy'if key=='extrapred'else '.npz'))
            doc=read(f.with_suffix('.json'))
            assert doc['time']<plan['start'] and sha(f)==doc['digest']
            if key=='pred':
                assert doc['code']==sha(ROOT/'tests/gpt5/p4685_predict.py')
                assert doc['development']==sha(B/(tag[0]+'t')/'done.json')
        for k,h in read(d/'done.json').items():assert sha(d/k)==h
        print(stage,n,max(audit['errors'].values()),end,flush=True)
    for tag in models:
        assert read(B/f'{tag}_audit.json')['scale']<.001
        assert len(read(B/f'{tag}_metrics.json')['contrasts'])==4
        d=read(B/f'{tag}_clarity.json')
        for key,n in [('paths',2304),('dose',256),('geometry',492),('clarity',768)]:
            with (B/f'{tag}_{key}.csv').open(encoding='utf-8-sig')as f:
                rows=list(csv.DictReader(f))
                assert len(rows)==n
                if key=='clarity':
                    for i,method in enumerate(['Hidden','Revealed']):
                        assert sum(r['inner']=='True'for r in rows[384*i:384*i+192])==d['different'+method]['hit']
    for k in ['questions','map','forecast','dose','clarity','paths','third']:Image.open(B/(k+'.png')).verify()
    dest=B/'final.json'
    files=sorted([f for f in B.rglob('*') if f.is_file()and f!=dest]+list((ROOT/'tests/gpt5').glob('p4685_*.py')))
    if '--seal'in sys.argv:
        assert not dest.exists()and (B/'README.md').is_file()
        write(dest,dict(phase=4685,time=time.strftime('%F %T'),offline=True,n=len(files),size=sum(f.stat().st_size for f in files),
            files={f.relative_to(ROOT).as_posix():sha(f) for f in files}))
    if dest.exists():
        doc=read(dest)
        assert set(doc['files'])=={f.relative_to(ROOT).as_posix()for f in files}
        for f,h in doc['files'].items():assert sha(ROOT/f)==h
        print('verified',doc['n'],doc['size'],sha(dest))
if __name__=='__main__':main()
