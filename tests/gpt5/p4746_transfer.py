"""Use forecast made on the opposite name as-is. No behavioral endpoint in the prediction."""
from p4746_score import *
def assess(tag):
    d=R/tag;doc=read(R/f'{tag}.json');m=np.load(d/'metrics.npz')
    e=np.load(d/'early.npz');l=np.load(d/'live.npz')
    actual=l['delta'][np.isin(l['blocks'],windows[tag][0])].sum(0,dtype=float)
    idx=np.arange(len(actual))
    results={}
    for j in [0,8,14]:
        p=e['p'+str(j)].sum(0,dtype=float)
        def compare(q):
            return np.stack([cos(actual,q[idx^r]) for r in [1,3,5,7]],1)
        sims=compare(p);true=compare(actual)
        sub={}
        for key in ['main','daily','plant','clean','near','known','flower','season','dual','seasonClean']:
            f=m['mask_'+key]
            if not f.any():continue
            def summary(mat):
                a=mat[f];win=(a[:,0]>a[:,1:].max(1))
                return [len(a),int(win.sum()),float(win.mean()),*a.mean(0).tolist()]
            sub[key]=dict(forecast=summary(sims),actual=summary(true))
        results[str(j)]=sub
    # Only scores already made in original protocol used, no re-centering.
    write(R/f'{tag}_transfer.json',results)
    print(tag,[(j,np.round(z['main']['forecast'][2:],3).tolist())for j,z in results.items()])
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:assess(k)
