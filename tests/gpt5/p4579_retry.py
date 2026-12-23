"""Link identical protocols with smaller readout batches and freeze the additional transfer contrast."""
from p4579_base import *
bad=HOME79/'split1'
old=jsonread(bad/'offline_plan.json')
check(bad/'offline_plan.json',jsonread(O/'analysis_plan.json')['plan'])
check(bad/'runner.py.txt',old['code']['p4579_gpu.py'])
need(old['design']==config['design'] and old['snapshot']==config['snapshot'],'scope')
need(not (O/'retry.json').exists(),'duplicate')
save(O/'retry.json',dict(time=clock(),source=sha(bad/'local/index.json'),plan=sha(Z.parent/'offline_plan.json'),
    note='split1 T0 stopped at B39 under 1 GiB free after hidden computation. No scores. Unchanged controls. Host staging of final residual, 9-arm sequential readout with unchanged kernel, empty_cache at layer boundaries. Compare hs26 and all six dynamics hashes.',
    supplement='Secondary after long dynamics inspected, before scores. Predict paired seven-position state change at hs26 from measured paired h20 difference (thus requires early cut), isolating h26-h20 increments and A-only and inheritance-only effects. Fit shared real coefficients using old 142, apply new 438 both frames. Identity, own-position scalar, causal lower triangular (7x7 shared across 5120 coords) and training mean, optionally mean plus centered triangular. Score 1-SSE/energy vs zero on hidden differences. Include conditional A interaction. No future position in predictors. This is a controlled history response model, not prediction from the embedding.'))
print(clock())
