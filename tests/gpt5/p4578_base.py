"""Local analysis of the two factorial experiments."""
from p4577_base import *
from p4578_gpu import ROOT78,PR77,OLD77
D=ROOT78/os.getenv('P4578_STAGE','fixed1')/'local'
OUT78=ROOT78/'analysis'
meta=jsonread(D.parent/'offline_plan.json')
need(meta['design']['bank']==bank and D77==OLD77 and meta['parent']==PR77,'same panel')
check(D.parent/'offline_plan.json',jsonread(D/'index.json')['plan'])
check(HOME/'final.json',PR77)
check_write(ROOT78,512*2**20)
names=['late','B13','reverse','B13rev','unmask']
def get(f):
    a=np.load(D/f'score_{f}.npy')
    need(a.shape==(2320,5,9,11) and np.isfinite(a).all(),'score')
    return a.astype('f8')
def cube(x):
    # Global factors oriented E=0,F=1. State is the high bit.
    return np.concatenate([x[:,0,:8],x[:,2,7::-1]],1)
def oriented(x):
    z=x.copy()
    z[:,4,:8]=x[:,4,7::-1]
    return z
def freeze():
    OUT78.mkdir(exist_ok=True)
    need(not (OUT78/'scope.json').exists(),'frozen')
    save(OUT78/'scope.json',dict(time=clock(),source=sha(D.parent/'offline_plan.json'),
       additional='Exposed panel. All names, both cues, no outcome filtering. Compare measured single sum and double inclusion-exclusion vs best single or pair per bootstrap. Exploratory compact readout: estimate 3 shared coefficients on measured A,B,C by least squares on 142 old plants, evaluate on 438 new with same and other template. No test triple as input. Distinguish prediction before any intervention via ridge on clean hs8 alone. Also test frozen sum of predicted h8. Diagnostic contrast of focus within name and deviations within genus per form and focus. Secondary clean hs20 upper stage as later predictor of late reread only. Directly blocked F hard mask interpreted as removal + softmax redistribution. Report switching of 11 candidates with ties. No accuracy claims about all vocab.',
       signed='R=1-SSE(predicted vector, observed vector)/SSE(observed,0), comparison pointwise paired family bootstrap. Primary threshold on point estimate and paired improvement lower bound above zero. Also report transfer of fitted gains. Walsh on centered 11 scores, equal weight 16 states, fraction of variance over interventions. No inferred fraction of natural knowledge.'))
    print(clock(),meta['stage'],len(np.unique(fam)),np.unique(fam[:142]).size,np.unique(fam[142:]).size)
if __name__=='__main__':freeze()
