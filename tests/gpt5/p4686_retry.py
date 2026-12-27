"""Same threshold across torch and numpy inputs. No other change to the sealed runner."""
import p4686_run as experiment
from p4686_panel import B,old
def check(errors,key,v,tol=.005):
    err=float(abs(v).max())
    errors[key]=max(errors.get(key,0),err)
    assert err<tol,(key,err)

if __name__=='__main__':
    old.verify(B/'seal.json')
    old.verify(B/'retry.json')
    experiment.measure=check
    experiment.runner.B=B
    experiment.runner.start(experiment.run)
