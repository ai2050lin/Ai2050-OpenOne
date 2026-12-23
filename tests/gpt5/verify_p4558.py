"""P4558. Recheck both sealed sets. The original inventory predates the length supplement."""
import sys
import p4558_audit as original
from p4558_base import HERE,D,read,require,sha,verify
from p4558_length import CORE
from runpy import run_path

class CoreInventory:
    def glob(self,pattern):
        require(pattern=='p4558_*.py','inventory')
        core=read(D/'final.json')['code']
        current={p.name:sha(p) for p in HERE.glob(pattern)}
        extra=read(D/'length/offline_plan.json')['code']['p4558_length.py']
        require(current==dict(core,**{'p4558_length.py':extra}),'full inventory drift')
        return [HERE/k for k in core]

if __name__=='__main__':
    require(sha(D/'final.json')==CORE,'core manifest')
    require(verify('length')=='d8cd8cd6a6a486b647e8b8b67100c2de4367047dfc323f141a7ea8943e1d099d','length')
    sys.argv=[str(HERE/'p4558_length.py'),'verify']
    run_path(sys.argv[0],run_name='__main__')
    # Use the sealed core inventory for the original digest comparison only.
    # Imported verify() and prev() continue to use actual filesystem paths.
    original.HERE=CoreInventory()
    original.run()
