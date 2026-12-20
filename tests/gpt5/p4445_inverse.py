"""Arithmetic only. Invert BF16 addition at the residual boundary, by coordinate.
Assumes gradual underflow, IEEE binary32 addition, then RN-even to BF16.
Treat +0 and -0 as the same numerical value. Not a joint inversion of an MLP.
"""
import numpy as np
from p4445_capture import as_float,to_bits,require

def grid():
    magnitude=as_float(np.arange(0x7f80,dtype=np.uint16))
    return np.concatenate((-magnitude[:0:-1],magnitude))

def preimage(write,output):
    """Inputs are uint16 BF16 bit arrays. Return [lo,hi) indices into grid().
    An empty interval means incompatible, length one means unique given the
    write. Non-singleton intervals ignore constraints between coordinates.
    """
    w,h=np.asarray(write),np.asarray(output)
    require(w.dtype==h.dtype==np.uint16 and w.shape==h.shape,'equal-shaped BF16 bits required')
    w,h=as_float(w.ravel()),as_float(h.ravel())
    require(np.isfinite(w).all() and np.isfinite(h).all(),'nonfinite')
    domain=grid()
    def search(right):
        lo=np.zeros(w.size,dtype=np.int32)
        hi=np.full(w.size,len(domain),dtype=np.int32)
        with np.errstate(over='ignore',under='ignore'):
            while np.any(lo<hi):
                mid=(lo+hi)//2
                value=as_float(to_bits(domain[np.minimum(mid,len(domain)-1)]+w))
                below=(value<=h) if right else (value<h)
                lo,hi=np.where(below & (lo<hi),mid+1,lo),np.where(below,hi,mid)
        return lo.reshape(np.shape(output))
    return search(False),search(True)
