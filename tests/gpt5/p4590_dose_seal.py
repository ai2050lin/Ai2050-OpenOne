from p4590_compare import *
factors=[0.,.5,1.5]
def freeze():
    need(not (D/'dose_seal.json').exists(),'seal')
    d=verify90('path1')
    source=['fit.npz','residual.npz','pred.npz','path1/local/scores.npz','dose.md']
    u=np.load(D/'residual.npz');f=np.load(D/'fit.npz');s=np.load(d/'scores.npz');p=np.load(D/'pred.npz')
    signals={k:u[k]for k in ['form','last','bag','20','26','32']}
    signals.update(zero=f['allzero'],scaled=f['allscaled26'],embedding=p['cross_sens'],observed=cent((s['plus'][sl]-s['minus'][sl])*10))
    np.savez(D/'dose_pred.npz',**{k:np.array([(c-1)*v for c in factors])for k,v in signals.items()})
    save(D/'dose_seal.json',dict(time=clock(),code=sha(Path(__file__)),files={k:sha(D/k)for k in source+['dose_pred.npz']}))
    print(sha(D/'dose_seal.json'))
if __name__=='__main__':freeze()
