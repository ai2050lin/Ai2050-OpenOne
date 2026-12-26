"""Exchange-symmetric interaction test. Never uses these effects for early prediction."""
from p4645_score import *

def dual(tag):
    check_write(Y,1<<24)
    a=np.load(Y/(tag+'_items.npz'))
    y=a['margin']
    f,i,j=a['group'],a['i'],a['j']
    r=np.arange(len(i))^1
    assert (i[r]==j).all() and (j[r]==i).all() and (f==f[r]).all()
    d=y-y[:,:1]
    inter=d[:,3]-d[:,1]-d[:,2]
    even=(inter+inter[r])/2
    out=dict(even=ratio(f,sq(even),sq(inter)),relative=ratio(f,sq(inter),sq(d[:,7])))
    def metric(t,hat):
        actual=y[:,t].argmax(1)
        start=y[:,0].argmax(1)
        end=(y[:,0]+hat).argmax(1)
        return dict(gain=ratio(f,sq(d[:,t])-sq(d[:,t]-hat),sq(d[:,t])),
                    hits=int(((actual!=start)&(actual==end)).sum()),fp=int(((start==actual)&(start!=end)).sum()))
    for t in [3,7]:
        ix=[1,2] if t==3 else [1,2,4]
        raw=d[:,ix].sum(1)
        odd=(raw-raw[r])/2
        circ=(d[:,ix]-d[r][:,[t^z for z in ix]]).mean(1)
        def loss(h):return sq(h-d[:,t])
        # Expected squared error under uniform replacement by a disjoint same-family action.
        null=np.full(len(i),np.nan)
        for k in range(len(i)):
            pool=(f==f[k])&(i!=i[k])&(j!=j[k])&(i!=j[k])&(j!=i[k])
            if pool.any():null[k]=sq((raw[k]-raw[pool])/2-d[k,t]).mean()
        a0=np.isfinite(null)
        out[str(t)]=dict(raw=metric(t,raw),odd=metric(t,odd),complement=metric(t,circ),
             improvement=ratio(f,loss(raw)-loss(odd),loss(raw)),
             n=int(a0.sum()),families=len(set(f[a0])),overNull=ratio(f[a0],(null-loss(odd))[a0],null[a0]))
    out['kvQ']=metric(7,d[:,3]+d[:,4])
    write(Y/(tag+'_symmetry.json'),out)
    print(tag,out)
if __name__=='__main__':dual(sys.argv[1])
