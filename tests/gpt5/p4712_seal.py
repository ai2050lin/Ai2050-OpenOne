from p4712_panel import *
from pathlib import Path
if __name__=='__main__':
    check_write(R,8<<30)
    assert not (R/'seal.json').exists()
    snap=P/'p4697/snapshots.json'
    for f in [prev10/'final.json',snap]:
        old.verify(f);print('verified',f,len(read(f)),flush=True)
    files=[snap,prev10/'final.json',R/'protocol.md',R/'groups.json',*[R/(tag+'.json') for tag in MODELS]]
    files+=[Path(__file__).parent/f'p4712_{k}.py' for k in ['panel','run','predict','seal']]
    files+=[Path(__file__).parent/k for k in ['research_models.py','p4703_run.py','p4692_run.py','p4693_run.py','p4709_predict.py','p4710_panel.py']]
    for tag in MODELS:assert make(tag,groups())==read(R/(tag+'.json'))
    write(R/'seal.json',{str(f.resolve().relative_to(ROOT)):sha(f) for f in files})
    print('sealed',time.strftime('%F %T'))
