"""Read-only verification unless --seal is explicitly specified."""
from p4684_panel import *
from PIL import Image
def main():
    for name in ['seal','dose_lock','forecast_lock']:old.verify(B/(name+'.json'))
    with (B/'aligned.csv').open(encoding='utf-8-sig') as f:allrows=list(csv.DictReader(f))
    assert len(allrows)==832
    end=''
    for tag in models:
        for key in ['route','dose','audit','extra']:assert (B/f'{tag}_{key}.json').exists()
        for suffix,n in [('t',704),('',832),('i',352)]:
            root=B/(tag[0]+suffix)
            nums=read(root/'audit.json')
            doc=read(root/'plan.json')
            assert doc['offline'] and doc['tag']==tag and doc['start']>=end
            assert doc['seal']==sha(B/'seal.json')
            assert nums['n']==n and max(nums['errors'].values())<.005
            for file,h in read(root/'done.json').items():assert sha(root/file)==h
            progress=(root/'progress.log').read_text().splitlines()
            assert 'complete 100/100' in progress[-1]
            end=progress[-1][:19]
            print(tag,suffix,n,max(nums['errors'].values()),progress[-1])
        pred=read(B/f'{tag}_pred.json')
        assert pred['digest']==sha(B/f'{tag}_pred.npz') and pred['reorder']
        assert pred['time']<=read(B/tag[0]/'plan.json')['start']
        assert pred['code']==sha(code/'p4684_predict.py')
        doc=read(B/f'{tag}.json')
        with (B/f'{tag}_route.csv').open(encoding='utf-8-sig') as f:
            cases=list(csv.DictReader(f))
        assert len(cases)==832
        for i,v in enumerate(allrows):
            assert doc[i]['text']==v['text']==cases[i]['input']
            assert v[tag+'_1110']==cases[i]['1110']
            assert bool(v[tag+'_rescue'])==(i<704 and (i//8)%2==0)
        assert read(B/f'{tag}_audit.json')['mirror']<.005
    for name in ['cells','prediction','groups','dose']:
        Image.open(B/(name+'.png')).verify()
    dest=B/'final.json'
    files=sorted([p for p in B.rglob('*') if p.is_file()and p!=dest]+list(code.glob('p4684_*.py')))
    if '--seal' in sys.argv:
        assert not dest.exists() and (B/'README.md').exists()
        write(dest,dict(time=time.strftime('%F %T'),phase=4684,offline=True,n=len(files),
            size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    if dest.exists():
        data=read(dest)
        assert {p.relative_to(ROOT).as_posix() for p in files}==set(data['files'])
        for name,value in data['files'].items():assert sha(ROOT/name)==value
        print('verified',data['n'],data['size'],sha(dest))
if __name__=='__main__':main()
