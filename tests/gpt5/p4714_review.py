"""Review each finished run without loading a model or invoking CUDA."""
from p4714_audit import audit
from p4714_score import *
from p4714_direction import direction
from p4714_robust import robust
from p4714_disjoint import L
def review(base,tag):
    check_write(base,1<<28)
    score(tag,base)
    audit(tag,base)
    direction(tag,base)
    robust(tag,base)
if __name__=='__main__':
    for base in (R,L):
        for tag in MODELS:
            f=base/tag[0]
            if 'wait' in sys.argv:
                for i in range(300):
                    if (f/'done.json').exists():break
                    if (f/'error.log').exists():raise RuntimeError((f/'error.log').read_text('utf8'))
                    time.sleep(3)
            elif 'ready' in sys.argv and not (f/'done.json').exists():continue
            print(base.name,tag,flush=True)
            review(base,tag)
