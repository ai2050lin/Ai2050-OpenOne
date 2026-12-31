"""Bind inherited local readback to P4798 instead of P4797."""
from p4798_lock import *
import p4798_lock as frozen
def verified(stage):
    for k,v in read(R/stage/'done.json').items():assert sha(R/stage/k)==v,k
    return read(R/stage/'outputs.json')
frozen.verified=verified
if __name__=='__main__':frozen.build()
