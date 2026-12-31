"""Only qualify the shadowed P4776 writer preparation. No changed arms, input or scoring."""
import p4777_main as h
import p4776_main as old
from p4777_panel import R,src,write,sha,ROOT
h.prepare=old.prepare
h.M=R/'main2'
if __name__=='__main__':
    assert not (R/'main2_seal.json').exists()
    paths=[src/'p4777_resume.py',R/'seal.json',*(R/'main').iterdir()]
    write(R/'main2_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in paths})
    h.runtime.run(h.main,'main2')
