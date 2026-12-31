"""Disable source blocking hooks in the fixed dose diagnostic."""
import p4802_signed as s0
from p4802_signed import *
if __name__=='__main__':
    verify(R/'signed.json')
    if 'seal'in sys.argv:
        assert not (R/'signed_retry.json').exists()
        write(R/'signed_retry.json',links([src/'p4802_signed_retry.py',R/'signed.json',R/'signed/error.log']))
    else:
        verify(R/'signed_retry.json')
        s0.scale=read(R/'scale.json')
        engine.ARMS=['natural']+[p+str(i)for p in ['plus','minus']for i in [9562,12412,1409]]
        engine.block=lambda *args:None
        engine.intervene=s0.fixed;engine.stage='dose';engine.go('glm')
