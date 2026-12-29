"""Exploratory early cross-context transfer with no output labels."""
from p4702_score import *
def cos(x,y):return dot(x,y)/np.maximum(np.sqrt(sq(x)*sq(y)),1e-16)
def analyze(tag):
    root=R/tag[0]
    assert read(R/'geometry_lock.json')['hash']==sha(R/'geometry_protocol.md')
    result={}
    f=np.array([j for j in range(32) if j%4 in (0,3)])
    e=f[(f//4%4==0)]
    for k in [8,14]:
        data=np.load(root/f'hs{k}.npy',mmap_mode='r')
        rows={}
        for col,label in [(1,'noun'),(4,'six'),(5,'it'),(6,'last')]:
            diff=(data[1::2,col]-data[::2,col]).astype(float).reshape(2*N,32,-1)
            z=diff[N:]-diff[:N].mean(0)
            def compare(a,b):
                x=z[:,a];y=z[:,b]
                good=cos(x,y)
                # All other held groups. Each group is the bootstrap unit, references fixed.
                bad=sum(cos(x,np.roll(y,r,0))for r in range(1,N))/(N-1)
                return dict(align=ci(total(good)/(N*len(a))),control=ci(total(bad)/(N*len(a))),
                    diff=ci(total(good-bad)/(N*len(a))))
            v=dict(remaining=ratio(sq(z[:,f^1]),sq(z[:,f])),focus=compare(f,f^1),
                sameDistance=compare(e,e^12),distance=compare(f,f^8),relation=compare(f,f^16),
                sameOrderPower=ratio(sq(z[:,e^12]),sq(z[:,e])))
            if col==1:
                v['causalMax']=float(np.abs(z[:,f]-z[:,f^1]).max())
                assert v['causalMax']<.005
            rows[label]=v
        result[str(k)]=rows
        print(tag,k,'off/on, focus, same distance, delay, relation',np.round([[v['remaining'][0]]+[v[j]['align'][0]for j in ('focus','sameDistance','distance','relation')]for v in rows.values()],4))
    write(R/f'{tag}_geometry.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
