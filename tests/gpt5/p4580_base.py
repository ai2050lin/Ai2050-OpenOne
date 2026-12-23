"""P4580 analysis. No model load, old participants, all rows retained."""
from p4579_base import *
from p4580_gpu import ROOT80,PR79,assignment
B=ROOT80/'analysis'
U=ROOT80/os.getenv('P4580_STAGE','trace1')/'local'
check_write(ROOT80,2*2**30)
B.mkdir(exist_ok=True)
plan=jsonread(U.parent/'offline_plan.json')
check(U.parent/'offline_plan.json',jsonread(U/'index.json')['plan'])
check(HOME79/'final.json',PR79)
need(plan['design']['bank']==bank and plan['snapshot']==ix['snapshot'] and plan['parent']==PR79,'panel')
names=['self','Q','K','QK','V','QV','KV','QKV']
def unpack(x):
    return (x.astype('u4')<<16).view('f4') if x.dtype=='uint16' else x
def take(key,f):
    return unpack(np.concatenate([np.load(U/f'{key}_{f}_{c}.npy')for c in (0,1)]))
def save80(n,x):
    dst=B/n
    if dst.exists():need(jsonread(dst)==json.loads(json.dumps(x)),n)
    else:save(dst,x)
def freeze80():
    save80('scope.json',dict(plan=sha(U.parent/'offline_plan.json'),
      ranks='Select one balanced head with largest combined reduction of error on old long QKV arms aggregated over directions, ratio of sums by sampled row. Test on new short rows assigned this head vs mean of two other balanced heads. Same GQA vs different is exploratory, few pairs. Fourth selected head from local change is a separate oracle, not the ranked head. Compare to closest local norm balanced control when distinct. No exclusions for ties or zero response.',
      trace='Signed fraction dot(projected stage increment, native V F-E) / energy(F-E) pooled over real pieces and groups. Two ledgers: local RMS and final RMS (separate normalization term for embedding). Windows B0-7/8-19/20-25. Subsets unchanged first, other interior, terminal, KV group. Magnitude not importance. Also compare direct earlier projected V to final. V forecast split old/new by genus, fit per piece on all names, both foci. Mean within position role training; ridge1 residual models own, prefix (.65), joint, clean h8, and h8 minus embedding. Report on all and novel tokens, last pieces, F vs F-E. Relative SSE vs role average.',
      score='All-head single B26 response E to F Q,K,V,KV,QKV and reverse V. Predict centered 11-vector shifts from F before intervention. Ridge1 centered cosine kernels, length/form/focus, embedding, h8, q26, terminal, unweighted mean, name attention weighted, product with query, plus paired F-E control not a forecast. Same and opposite frames. Relative to zero. Within genus and within focus. Probe same genus cross-name identification with rank among all name mates after genus centering, interpret descriptively.'))
if __name__=='__main__':freeze80()
