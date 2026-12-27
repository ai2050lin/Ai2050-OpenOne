"""Wait for the existing research lease without disturbing the current job."""
from p4683_run import *
from shared.dist_protocol.mechanism_trace import GpuLease
class Queue(GpuLease):
    def acquire(self):
        start=time.time()
        while True:
            try:return super().acquire()
            except RuntimeError as e:
                if 'leased' not in str(e) or time.time()-start>1800:raise
                with (B/'queue.log').open('a',encoding='utf8') as f:
                    print(time.strftime('%F %T'),s.tag,'waiting',int(time.time()-start),'sec, limit 1800s',file=f,flush=True)
                time.sleep(8)
if __name__=='__main__':
    old.verify(B/'seal.json')
    runner.B=B
    s.GpuLease=Queue
    runner.start(run)
