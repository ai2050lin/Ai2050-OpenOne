"""Only fix tensor/NumPy absolute value interoperability. Frozen code left intact."""
import p4682_run as run
from p4682_panel import *

def check(self,name,a,b):
    err=float(abs(a-b).max())
    assert err<.005,(name,err)
    self.errors[name]=max(err,self.errors.get(name,0.))

if __name__=='__main__':
    old.verify(B/'seal.json')
    old.verify(B/'retry.json')
    run.Bridge.check=check
    run.runner.B=B
    run.runner.start(run.go)
