"""Time-ordered blind forecasts. This module never loads held downstream targets."""
from p4582_entry import *
from p4582_fit import FIT,un,rows82,model_features,M,threadpool_limits
PRED=R82/'predict'
def predict():
    begin=time.monotonic()
    p=jsonread(PANEL)
    owner,j,tok=rows82(p['rows'])
    fit=jsonread(FIT/'index.json')
    ix=jsonread(ENTRY/'index.json')
    need(ix['state']=='completed'and jsonread(ENTRY.parent/'offline_plan.json')['design']['material']==sha(PANEL),'blind')
    for k,h in fit['files'].items():check(FIT/k,h)
    for k,h in ix['files'].items():check(ENTRY/k,h)
    PRED.mkdir(exist_ok=False)
    posMean=np.load(FIT/'bias.npy')
    need(np.isfinite(posMean[:10]).all() and np.isnan(posMean[10]).all(),'development support')
    v=un(references('v'))
    posMean[10]=np.concatenate([v[:,0],v[:,0]-v[:,1]],1).mean(0)
    bias=posMean[j]
    h8=un(np.load(ENTRY/'h8.npy'))
    def emit(key,pred):
        need(pred.shape==bias.shape and np.isfinite(pred).all(),key)
        pred[j==0,1024:]=0
        np.save(PRED/(key+'.npy'),pred)
    emit('position',bias.copy())
    for k,x in [('emb',un(np.load(ENTRY/'h0.npy'))),('h8',h8),('read0',h8)]:
        a=np.load(FIT/(k+'.npz'))
        z=model_features(x,j,a['mu'],a['P'],3)
        emit(k+'_simple',bias+z[:,:a['P'].shape[1]]@a['simple'])
        emit(k,bias+z@a['coef'])
    z=np.load(FIT/'read24.npz')
    for m,key in enumerate(M):
        x=h8.copy()
        for i in range(24):
            with np.load(FIT/f'block{i}.npz')as a:
                x+=a['bias']+model_features(x,j,a['mu'],a['P'],m)@a[key]
        emit('roll_'+key,bias+model_features(x,j,z['mu'],z['P'],3)@z['coef'])
        elapsed=time.monotonic()-begin
        msg=f'{time.strftime("%Y-%m-%d %H:%M:%S")} rollout {m+1}/4 elapsed={elapsed:.2f}s eta={elapsed*(3-m)/(m+1):.2f}s'
        print(msg,flush=True)
        with (PRED/'log.txt').open('a')as df:print(msg,file=df)
    files={v.name:sha(v)for v in PRED.glob('*.npy')}
    save(PRED/'commit.json',dict(review=sha(R82/"material-review.txt"),time=time.strftime("%Y-%m-%d %H:%M:%S"),panel=sha(PANEL),protocol=sha(R82/'protocol.md'),input=sha(ENTRY/'index.json'),fit=sha(FIT/'index.json'),predictor=sha(Path(__file__)),files=files,claim='Predictions of F and F-E for native V on every name piece. No held-target calibration. Direction hypothesis alias closer than wrong. No claim of forecast of numerical color change.'))
    print('commit',sha(PRED/'commit.json'))
if __name__=='__main__':
    with threadpool_limits(limits=4):predict()
