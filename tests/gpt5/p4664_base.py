from p4609_panel import P,ROOT,Q,G,Tokenizer,check_write,read,write,sha
from pathlib import Path
import time
import numpy as np
B=P/'p4664'
old=P/'p4663'
code=Path(__file__).parent
if __name__=='__main__':
    check_write(B,8<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'source.json').exists()
    manifest=old/'final.json'
    assert sha(manifest)=='42bb4dd76fe097bb7b460760ac76d732916fef9401cbb38532afa07dfcd37de3'
    for k,h in read(manifest)['files'].items():assert sha(ROOT/k)==h,k
    sources=read(old/'sources.json')
    for k,h in sources.items():
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for f in [manifest,Path(__file__),old/'qr/scores.npz',old/'gr/scores.npz',old/'qr/writes.npz',old/'gr/writes.npz']:
        sources[str(f.relative_to(ROOT))]=sha(f)
    write(B/'source.json',sources)
