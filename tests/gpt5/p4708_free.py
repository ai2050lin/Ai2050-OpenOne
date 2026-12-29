"""Secondary decoder from the two prompts only, without the indexed slot/template."""
from p4708_predict import *
def free(tag,save=True):
    root=R/tag[0]
    if save:assert not(root/'endpoints.npz').exists() and not (R/f'{tag}_free.npz').exists()
    rows=read(prev07/f'{tag}.json')['three']
    t=np.array([i+256 for i,r in enumerate(rows)if r['mode']=='near'])
    e=np.load(prev07/tag[0]/'endpoints.npz')
    base=center(e['base'][t].astype(float));goal=center(e['14whole'][t].astype(float))
    diff=center(e['14drop'][t].astype(float))-base
    y=np.concatenate([base,goal,diff-diff[rotate(288)]],1)
    out={}
    for l in [0,8,14]:
        g=np.load(root/f'grams{l}.npz')
        h=(g['288A']+g['288B'])/2
        for label,z in [('ctx',h),('mix',(h+g['288N'])/2)]:
            ker=z+z*z
            mat=np.ones((289,289));mat[0,0]=0;mat[1:,1:]=ker[:288,:288]+.05*np.eye(288)
            b=np.linalg.solve(mat,np.vstack([np.zeros((1,33)),y]))
            out[label+str(l)]=b[0]+ker[:288,288:].T@b[1:]
    if save:
        fn=R/f'{tag}_free.npz'
        assert not (root/'endpoints.npz').exists()
        np.savez(fn,**out)
        write(R/f'{tag}_free_lock.json',{str(p.relative_to(ROOT)):sha(p)for p in (fn,root/'forecast.json',R/'supplement.md',Path(__file__).resolve())})
        print('extra locked',tag,time.strftime('%F %T'))
    return out
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:
        while not (R/tag[0]/'forecast.json').exists():
            if (R/tag[0]/'error.log').exists():raise RuntimeError(tag)
            print(tag,'awaiting sealed grams',time.strftime('%T'),flush=True)
            time.sleep(20)
        free(tag)
