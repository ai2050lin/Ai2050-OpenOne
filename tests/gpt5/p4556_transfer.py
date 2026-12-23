"""Resume failed calls summary; same GPU data, populate absolute dose summary for the ratios."""
import p4556_call as run0
from p4556_call import *
def dose_summary(row,agg,means,pairs):
    if not means:
        require(set(pairs)=={'attn','value','terminal'},'expected energy')
        means=dict(fullDose=pairs['attn'][1])
    return add(row,agg,means,pairs)
if __name__=='__main__':
    run0.add=dose_summary
    spec=dict(SPEC,repeat="Recompute calls after StopIteration on an empty means dict for the dose table. Include mean full dose alongside ratios. Same estimands and raw scores. No new model execution. Paired errors by frame, family intervals, individual and combined writes.",failed=sha(D/'calls/local/index.json'),initial=sha(D/'calls/offline_plan.json'))
    calc(protocol('transfer',spec,['transfer','call','internal','routes','identification'],['bridge','focus','material']),run0.run)
