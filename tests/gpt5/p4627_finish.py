from p4627_base import *
def finalize():
    check_write(U,1<<24)
    assert not (U/'final.json').exists()
    for name in ['atlas.html','README.md','robust.json','grad.json','check.json','matched.json','reuse.json','view-check.txt']:assert (U/name).stat().st_size>40
    for stage in ['pilot1','atlas1','fit1','test2','label1','grad1','matched1']:
        print(time.strftime('%T'),stage)
        verify27(stage)
    assert (U/'test1/error.log').exists()
    assert read(U/'grad1/audit.json')['err']<.002
    assert read(U/'matched1/audit.json')['plan']==sha(U/'matched.md')
    assert read(U/'label1/audit.json')['plan']==sha(U/'label-plan.md')
    for k,v in read(U/'locked.json').items():assert sha(U/k)==v
    files=[p for p in U.rglob('*') if p.is_file()]+[p for p in U.parent.parent.glob('p4627*')if p.is_file()]
    sizes=sum(p.stat().st_size for p in files)
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    write(U/'final.json',dict(time=time.strftime('%F %T'),offline=True,failed=['test1'],status='local review, no registration',size=sizes,files=hashes))
    print(len(files),sizes,sha(U/'final.json'))
if __name__=='__main__':finalize()
