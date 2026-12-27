"""Wait for the normal exclusive research GPU lock. Never remove or override it."""
from p4682_panel import *
from shared.dist_protocol.mechanism_trace import GpuLease
import subprocess
begin=time.time()
for model,stage in [('qwen','qt'),('glm','gt'),('qwen','q'),('glm','g')]:
    path=B/stage
    if (path/'done.json').exists():
        for f,h in read(path/'done.json').items():assert sha(path/f)==h
        continue
    while True:
        assert time.time()-begin<4200
        if path.exists():
            assert path.resolve()==Path('D:/AI2050/Ai2050-OpenOne/tests/gpt5/result/p4682')/stage
            assert not list(path.iterdir())
            path.rmdir()
        try:
            with GpuLease():pass
        except RuntimeError:
            with (B/'queue.log').open('a',encoding='utf8') as f:print(time.strftime('%F %T'),stage,'waiting for lease',round(time.time()-begin),file=f)
            time.sleep(12)
            continue
        proc=subprocess.run([sys.executable,'-u',str(code/'p4682_retry.py'),model,stage])
        if not proc.returncode:break
        if (path/'plan.json').exists() or not path.exists():raise RuntimeError(stage)
        time.sleep(12)
