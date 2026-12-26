"""Clean-run entry. The inherited Windows runner uses native separators for protocol.md."""
from p4639_base import *
def normalise():
    check_write(M,1<<20)
    p=M/'seal.json';doc=read(p);key=(M/'protocol.md').relative_to(ROOT)
    assert not (M/'early1').exists()
    assert doc[key.as_posix()]==sha(M/'protocol.md')
    doc[str(key)]=doc[key.as_posix()]
    write(p,doc)
if __name__=='__main__':
    prepare()
    normalise()
