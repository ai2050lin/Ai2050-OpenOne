"""Adapter for early's six-element bookkeeping records. Supply the four fields the summary needs."""
from p4556_early import *
import p4556_early as stage
def compact(t,blocks,*args):
    return summaries(t,[v[:4]for v in blocks],*args)
if __name__=='__main__':
    stage.summaries=compact
    prior=read(D/'early/offline_plan.json')
    require('too many values to unpack'in read(D/'early/local/index.json')['error']and prior['code']['p4556_early.py']==sha(HERE/'p4556_early.py'),'negative')
    spec=dict(prior['design'],repair="Original first 16 blocks completed but the aggregator unpacked 6 entries as 4 before saving. Pass first 4 fields; same computation, thresholds and gate. Do not count as independent.",negative=sha(D/'early/local/index.json'))
    gpu(protocol('replay',spec,['early','internal','replay'],['internal','identify','readout']),stage.run)
