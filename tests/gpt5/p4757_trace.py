"""Separate descriptive hidden geometry from frozen behavioral tests."""
from p4757_score import *
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def dot(x,y):return (x*y).sum(-1)
def angles(x):
    # Match frame 0 and frame 1, keeping other contexts apart by word. Derange by TWO words, never the paired foil.
    a,b=unit(x.reshape(32,2,-1)).transpose(1,0,2)
    good=dot(a,b)
    null=dot(a,np.roll(b,2,axis=0))
    return dict(selfCos=ci(good,16),otherCos=ci(null,16),gap=ci(good-null,16))
def measure(x):
    a,w,it=x[:,TRAIN:].astype(float).reshape(3,64,2,-1).transpose(0,2,1,3)[:,0]-x[:,TRAIN:].astype(float).reshape(3,64,2,-1)[:,:,1]
    return dict(own=angles(a),wordInteraction=angles(a-w),vsIt=angles(a-it),rms=float(np.sqrt(np.mean((a-w)**2))),ratio=float(np.linalg.norm(a-w)/max(np.linalg.norm(a),1.e-12)))
def trace(k):
    d=R/k;out={};units={};doc=read(R/(k+'.json'))
    for j in read(d/'audit.json')['points']:
        roles=np.load(d/f'roles{j}.npy')
        h=np.load(d/f'h{j}.npy')[:,TRAIN:].astype(float)
        assert np.array_equal(h[-1],roles[0,TRAIN:])
        out[j]=dict(state=measure(roles),locations=[angles(u[::2]-u[1::2])for u in h])
    for j in doc['layers']:
        z=np.load(d/f'z{j}.npy',mmap_mode='r')[:,1].reshape(6,N,-1)[::2]
        p=np.load(d/f'pred{j}.npz')
        units[j]={name:measure(z[:,:,p[name]])for name in ['chosen','ctrl','new']}
    a=np.load(R/(k+'_matrix.npz'))
    y=np.load(d/'effects.npz')['lp']
    # Endpoint on proper teacher-forced suffix: content plus probability of period.
    mm=np.stack([two(u)for u in y]);r,b=a['axes'].transpose(1,0,2)
    ok=r>abs(b)
    rows=read(R/'rows.json')
    cases=[]
    for i in range(r.shape[1]):
        n=TRAIN+2*i
        cases.append(dict(id=n,word=rows[n]['word'],frame=rows[n]['frame'],before=float(r[0,i]-abs(b[0,i])),
            after=float(r[3,i]-abs(b[3,i])),drop=float(r[0,i]-r[3,i]),lost=bool(ok[0,i]and not ok[3,i]),
            periodChange=bool(mm[0,i]!=ok[0,i]),periodLoss=bool(mm[0,i]and not mm[3,i]),
            dynamic=A[int(a['selected'][i])]))
    return dict(states=out,units=units,cases=cases)
if __name__=='__main__':
    for k in MODELS:
        o=trace(k)
        print(k,[(j,round(v['state']['wordInteraction']['gap'][0],3))for j,v in o['states'].items()])
        write(R/(k+'_trace.json'),o)
