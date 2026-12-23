"""P4579 definitions. The reused assets are only read, never written."""
from p4578_base import *
from p4579_gpu import HOME79,PRE78,FEATURE
Z=HOME79/os.getenv('P4579_STAGE','split2')/'local'
O=HOME79/'analysis'
config=jsonread(Z.parent/'offline_plan.json')
check(Z.parent/'offline_plan.json',jsonread(Z/'index.json')['plan'])
need(config['design']['bank']==bank and config['snapshot']==ix['snapshot'] and config['parent']==PRE78,'dataset')
check(ROOT78/'final.json',PRE78)
check_write(HOME79,1024*2**20)
groups=['E','EA','F','FA']
arms=['base','Q','K','QK','V','QV','KV','QKV','rotV']
branches=['historyQ','gate','up','both']
def scores79(f):
    x=np.load(Z/f'score_{f}.npy').astype('f8')
    need(x.shape==(2320,6,9,11) and np.isfinite(x).all(),'scores')
    return x
def freeze():
    O.mkdir(exist_ok=True)
    need(not (O/'analysis_plan.json').exists(),'already frozen')
    save(O/'analysis_plan.json',dict(t=clock(),plan=sha(Z.parent/'offline_plan.json'),
       calibration='A intervention clamp changes history only after B25. Compare to opposite history with original B and C. Report projection, normalized power, error reduction, changes to answer. Negative G can indicate off-axis damage. Signed additivity for gate+up and QKV. Report A modification of per-arm gain and difference of changes. Raw diagnostic on Q attention, name mass, O, gate product, MLP and output by position and block. Denominators relative to original A. Full gate/up half-interaction symmetric split signed, not a causal percentage.',
       predictor='No tuning. Fit old 142 and test new 438 like P4578. Mean, form x cue x length, embedding, previous predicted h8, hs8 name+queries product, normal hs20/26 3 queries (newline,flower,final), normal hs8 name jointly with later 3 query average and product, separate paired control using actual hs26 E and F. Ridge1, training-centered cosine kernels, target change of Q,K,V,KV,QKV for E recipient, A modification of KV, history gate and up, and reverse KV from F. Predict signed 11-vectors; within-genus diagnostic and focus contrast. Compare new hs26 features vs matched hs20 and length/word form proxy. Do not call same panel blind.',
       file_order='hs26 [2320,4,7,5120] BF16 bits E EA F FA. dynamics [2320,2,7,23]: E and F recipient, 8 pairs of baseline mean square and A-change mean square, name mass baseline/changed, gate and up symmetric changes squared, inner product, product delta squared FP32, gate sign mismatch. score [2320,6,9,11].'))
    print(clock(),config['stage'],FEATURE)
if __name__=='__main__':freeze()
