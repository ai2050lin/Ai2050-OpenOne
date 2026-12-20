"""Isolated array-layout and arithmetic stress check, not trained-model data."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
import sys
from pathlib import Path
import time
import numpy as np
import p4446_scalar as s
from test_p4446_scalar import rectangle,bits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from deploy.storage_policy import check_write

if __name__=='__main__':
    work=Path(__file__).parent/'result/p4446/engineering'
    check_write(work,4*2**20)
    started=time.monotonic()
    g,x,y=rectangle()
    g=np.tile(np.vstack([g,g[0]]),(1,8704))
    x=np.tile(np.vstack([x,bits([[1,0,.5,.5]])]),(1,1280))
    def tick(done,total):
        elapsed=time.monotonic()-started
        if done==0 or done==total or elapsed-tick.last>=4:
            eta=f'{elapsed*(total-done)/done:.2f}s' if done else 'pending first tile'
            print(f'fixture {done}/{total} elapsed={elapsed:.2f}s ETA={eta}',
                  flush=True)
            tick.last=elapsed
            check_write(work,2**20)
        if elapsed>120:
            raise TimeoutError('CPU fixture budget')
    tick.last=0
    counts,picks,partition=s.scan(g,x,y+[-1],tile=(128,512),tick=tick)
    expected=8704*1280
    s.require(counts=={0:0,1:0,2:expected,3:expected},'wrong counts')
    s.require(sum(partition.values())==17408*5120,'incomplete width')
    s.require(all(s.audit(g,x,y+[-1],p)['passed'] for p in picks.values()),'failed replay')
    print('Synthetic layout only. Four cue types repeated, five rows.',counts,partition,flush=True)
