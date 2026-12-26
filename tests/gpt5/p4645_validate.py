"""Independent recount by masking a whole edge, without fitting a node score."""
from p4645_score import *
def validate(t):
    p=verified45(t[0]+'map1')
    a=np.load(p/'index.npz')
    raw=np.load(p/'test.npy').astype(float)
    codes=a['pairs'][a['test']]
    rows=read(Y/'panel.json')['rows']
    blocks=defaultdict(list)
    for k,(i,j) in enumerate(codes):
        if k%2==0:blocks[rows[i]['genus'],rows[i]['qwen']['e'],rows[i]['glm']['e']].append(k)
    sum0=defaultdict(list)
    actions=raw[:,1:8]-raw[:,0:1]
    u=actions[:,6]
    three=actions[:,[0,1,3]].sum(1)
    r=np.arange(len(u))^1
    est=(three-three[r])/2
    err=defaultdict(list)
    for k in range(len(u)):
        family=rows[codes[k,0]]['family']
        err[family].append([np.var(est[k]-u[k]),np.var(u[k])])
    for indices in blocks.values():
        if len(indices)<3:continue
        assert sorted(codes[indices,0])==sorted(codes[indices,1])
        family=rows[codes[indices[0],0]]['family']
        score=[]
        for k in indices:
            rest=[j for j in indices if j!=k]
            true=(actions[k]-actions[k+1])/2
            predicted=(actions[np.array(rest)+1]-actions[rest]).sum(0)/2
            score.append(np.array([np.var(predicted-true,axis=1),np.var(true,axis=1)]))
        sum0[family].append(np.mean(score,axis=0))
    def gain(data):
        e,v=np.mean([np.mean(x,axis=0)for x in data.values()],axis=0)
        return 1-e/v
    g=gain(sum0);s0=gain(err)
    assert abs(s0-read(Y/(t+'_symmetry.json'))['7']['odd']['gain'][0])<1e-10
    ref=read(Y/(t+'_loop.json'))['all']
    for i in [1,2,3,4,7]:assert abs(ref[str(i)]['gain'][0]-g[i-1])<1e-10
    return dict(families=len(sum0),loop=g.tolist(),odd=s0)
if __name__=='__main__':
    check_write(Y,1<<20)
    out={k:validate(k)for k in ['qwen','glm']}
    print(out);write(Y/'validate.json',out)
