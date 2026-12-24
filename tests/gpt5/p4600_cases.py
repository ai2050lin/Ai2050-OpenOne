"""Compact, complete target/frame/reference index and independently check the source of prior run."""
from p4600_verify import *
def pack(tag):
    dr=valid(tag)
    failed=D/'test1/local'
    p=jsonread(failed.parent/'offline_plan.json');idx=jsonread(failed/'index.json')
    check(Path(__file__).with_name('p4600_gpu_v1.py'),p['code']['p4600_gpu.py'])
    need(idx['state']=='failed'and 'prefix0'in idx['error'],'first run')
    for k in [0,8,14]:
        check(dr/f'hs{k}.npy',idx['files'][f'hs{k}.npy'])
    first=np.load(failed/'trace.npz');sec=np.load(dr/'trace.npz')
    diagnostics={}
    for s in [0,8]:
        a=first[f'{s}_31_13'];b0=sec[f'{s}_31_13']
        diagnostics[str(s)]=float(np.sum(abs(a[:,:,2]-b0[:,:,2]))/np.sum(b0[:,:,2]))
    rows=jsonread(D/'panel.json')['panel']
    A=readscores(dr,rows)
    subset=['natural','single']+[f's{s}m{k}'for s,k in branches]
    parts=A[[labels60.index(k)for k in subset]]
    top=parts.argmax(-1)
    ref=top[0]
    diff=parts-parts[:1]
    rmse=((diff-diff.mean(-1,keepdims=True))**2).mean(-1)**.5
    sortedP=np.sort(parts,axis=-1)
    gaps=sortedP[...,-1]-sortedP[...,-2]
    samples=[dict(name=x['target']['name'],family=x['target']['family'],gold=x['gold'],refs=[v['name']for v in x['refs']])for x in rows]
    summary={}
    for name,h in zip(subset,top):
        same=h.max(2)==h.min(2);ok=(h==ref).all(2)
        summary[name]=dict(allSame=int(same.sum()),allRight=int(ok.sum()),stableWrong=int((same&~ok).sum()),changed=int((~same).sum()))
    candidates=[i for i,v in enumerate(rows)if (ref[i]==v['gold']).all() and ref[i,0,0]==ref[i,1,0]]
    print('double-correct',candidates)
    print('with reference flip',[i for i in candidates if np.ptp(top[2,i],axis=-1).any()])
    print('checks',diagnostics)
    save(D/'cases.json',dict(arms=subset,names=samples,hues=HUES,top=top.tolist(),margin=gaps.round(3).tolist(),error=rmse.round(3).tolist(),summary=summary,kernel=diagnostics))
if __name__=='__main__':pack(sys.argv[-1])
