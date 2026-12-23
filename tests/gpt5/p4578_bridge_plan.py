"""Secondary prediction fixed before any hs20 vector fit. Old exposure acknowledged."""
from p4578_base import *
dst=OUT78/'bridge_scope.json'
need(not dst.exists(),'duplicate')
save(dst,dict(time=clock(),parent=sha(OUT78/'scope.json'),kind='exploratory. Long B13 hs14 and hs20 aggregate errors inspected. Not a blind trial.',
    aim='Predict F-E vector at seven hs20 positions, testing whether hs8 contains transferable dynamic response. Same train/test split, ridge 1, mean, length+form+cue, embedded sum, P4577 frozen estimated h8 sum, clean name, clean name + two clean queries, additive vs product on normalized centered cosines. Also paired hs8 name sum F-E with and without two clean query features, explicitly needs E upstream simulation. Separately score final E->F ABC and B13 changes using same kernels, no target or hidden labels as inputs.',
    metrics='1-SSE/sum of squares over 7 x 5120, by position, within genus and focus difference. Evaluate on new genera and other template. Compare product to additive and strongest single view. Family resample pointwise 4000. Do not infer transfer of individual identity from pooled score. Store per-plant SSE and sufficient hashes.'))
print(clock(),sha(dst))
