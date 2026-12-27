"""Launch supplemental reads after both primary runs have finished and released the GPU."""
from p4682_panel import *
from shared.dist_protocol.mechanism_trace import GpuLease
import subprocess
start=time.time()
def wait_for(key):
    assert time.time()-start<3300
    with (B/'second.log').open('a',encoding='utf8') as f:
        print(time.strftime('%F %T'),key,round(time.time()-start),file=f)
    time.sleep(12)
while not all((B/k/'done.json').is_file() for k in ['q','g']):
    assert not any((B/k/'error.log').exists() for k in ['gt','q','g'])
    wait_for('wait for both primary runs')
for tag in models:
    d=B/(tag[0]+'l')
    if (d/'done.json').exists():continue
    while True:
        try:
            with GpuLease():pass
            break
        except RuntimeError:wait_for('GPU busy')
    subprocess.run([sys.executable,'-u',str(code/'p4682_late.py'),tag,d.name],check=True)
    subprocess.run([sys.executable,'-u',str(code/'p4682_late_stats.py'),tag],check=True)
