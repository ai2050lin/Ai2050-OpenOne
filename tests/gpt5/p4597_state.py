"""Post-seal teacher forcing and error in the joint mean and half difference."""
from p4597_predict import *
def state97():
    guard97();valid97('grad1')
    for k,h in jsonread(D/'seal.json')['inputs'].items():check(ROOT/k,h)
    rr,n,d,ct,i,j,f,E,H=setup97()
    m=len(H[8]);held=rr[n:];c=ct[:330]
    g=Family(np.array([held[v['a']]['family'] for v in c]))
    lengths=np.array([v['end']-5 for v in held])
    off=np.r_[0,lengths.cumsum()]
    idx=[np.concatenate([np.arange(off[v[k]],off[v[k]+1]) for v in c]) for k in 'ab']
    a,b0=idx
    spans=np.r_[0,[lengths[v['a']] for v in c]].cumsum()
    need(np.array_equal(j[m:][a],j[m:][b0]),'position')
    U=np.load(D/'grad1/local/basis.npz')['active']
    M=pos(held)[1]<11
    Y={k:raw(D96/'test1/local',k)[M] for k in H}
    Z={p.stem:np.load(p,mmap_mode='r')for p in D.glob('*.npy')}
    def go(l,r,x,local=False):
        return transition(i,j,f,np.concatenate([H[l],x]),H[l],H[r],local)[m:].copy()
    def err(v):
        out={}
        for part,x in [('full',v),('projected',v@U)]:
            for sign,label in [(1,'S'),(-1,'D')]:
                s=((x[a]+sign*x[b0])*.5)**2
                out[part+label]=np.add.reduceat(s.mean(1,dtype=float),spans[:-1])/np.diff(spans)
        return out
    report={};rows={}
    def measure(label,target,options):
        e={k:err(x-target) for k,x in options.items()}
        r={}
        for key in e['copy']:
            r[key]={}
            for tag,u in e.items():
                rows[label+'_'+key+'_'+tag]=u[key]
                r[key][tag]=dict(mse=g.avg(u[key]),vsCopy=g.compare(u[key],e['copy'][key])['gain'])
                if tag in ['local','direct','teacher']:r[key][tag]['jointGain']=g.compare(e['joint'][key],u[key])['gain']
        report[label]=r
        print(clock(),label,'vs copy',*[round(v['joint']['vsCopy'][0],4)for v in r.values()],flush=True)
    measure('E8',Y[8],dict(copy=E[m:],joint=Z['in8']))
    measure('E14',Y[14],dict(copy=E[m:],joint=Z['joint14'],local=Z['local14']))
    measure('E20',Y[20],dict(copy=E[m:],joint=Z['joint20'],local=Z['local20'],direct=Z['direct20']))
    j14=go(8,14,Y[8]);l14=go(8,14,Y[8],True)
    measure('H8to14',Y[14],dict(copy=Y[8],joint=j14,local=l14))
    teacher=go(14,20,Y[14])
    measure('H14to20',Y[20],dict(copy=Y[14],joint=teacher,local=go(14,20,Y[14],True)))
    measure('H8to20',Y[20],dict(copy=Y[8],joint=go(14,20,j14),local=go(14,20,l14,True),direct=go(8,20,Y[8]),teacher=teacher))
    save(D/'state.json',report);np.savez(D/'loss.npz',**rows)
if __name__=='__main__':state97()
