"""Test whether the frozen joint kernel recovers attention and MLP increments by layer."""
from p4575_positions import *
def run():
    check_write(AN,100*2**20)
    save(AN/'trajectory_plan.json',dict(phase=4575,source=sha(AN/'kernel.json'),code=sha(Path(__file__)),method='Exploratory decomposition, frozen decay and equal-trace controls. Fit attention/MLP writes separately. Compare per step to own-only. Sum must reproduce endpoint.'))
    n=start[1336];ix=np.flatnonzero((owner<1336)&(owner%2==0));jx=ix+lens[owner[ix]]
    sample=np.r_[ix,np.arange(n,len(owner))];m=len(ix)
    x=field('state',0,0)
    e=norm(x[sample]);pos=loc[sample]
    history=np.zeros_like(e)
    for j in range(1,len(e)):
        if pos[j]:history[j]=.65*history[j-1]+e[j-1]
    h=norm(history)
    a=e@e[:m].T;c=h@h[:m].T
    ordinal=1+.0625*(pos[:,None]==pos[None,:m])
    joint=.5*a+.25*(c+a*c)+.5*((pos[:,None]==0)&(pos[None,:m]==0))
    def weights(q):
        return la.solve(q[:m]+np.eye(m),q[m:].T,assume_a='pos',check_finite=False).T.astype('f4')
    w=np.stack([weights(ordinal+k) for k in (a,joint)])
    timer=time.monotonic()
    result=[];tr=start[1336:]-n
    running=np.zeros((2,len(e)-m,5120),'f4')
    current=x
    def mse(v):return np.square(v).mean((1,2),dtype=float).tolist()
    for l in range(8):
        entry={}
        for channel,j in [('attn',-2),('mlp',-1)]:
            y=field('state',l,j)
            change=y-current
            estimate=w@(.5*(change[ix]+change[jx]))
            running+=estimate
            entry[channel]=mse(estimate-change[n:])
            current=y
        delta=running-(current[n:]-x[n:])
        entry['pieces']=mse(delta);entry['name']=mse(np.add.reduceat(delta,tr,axis=1))
        result.append(entry)
        sec=time.monotonic()-timer
        with (AN/'progress.log').open('a',encoding='utf8')as f:
            print(f'{clock()} decomposition {l+1}/8 elapsed={sec:.1f}s ETA={sec*(7-l)/(l+1):.1f}s',file=f,flush=True)
    need(np.allclose(result[-1]['name'],[jsonread(AN/'kernel.json')[k]['summed']for k in ['own','interaction']],atol=.0001),'static decomposition drift')
    save(AN/'trajectory.json',result);print(result[0],result[-1])
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
