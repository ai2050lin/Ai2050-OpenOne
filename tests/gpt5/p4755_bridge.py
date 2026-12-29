"""Exploratory. Separate fixed gloss bias and response to changing role. Never fit a new arm."""
from p4755_score import *
def link(k):
    raw=np.load(R/k/'continued.npz')
    u=raw['lp'].astype(float)/raw['mask'].sum(1)[None,:,None]
    diff=u[:,:256]-u[:,256:]
    s=(diff.sum(-1)*(1-2*(BASE%2))).reshape(len(FULL),-1,2)
    bias=(s[:,:,0]-s[:,:,1])/2
    role=s.mean(-1)
    assert np.array_equal(role>abs(bias),(s>0).all(-1))
    good=role[0]>abs(bias[0])
    out=dict(positive=int((role[0]>0).sum()),insufficient=int(((role[0]>0)&~good).sum()),
         absoluteBias=ci(abs(bias[0])),signal=ci(role[0]),byArm={})
    first=diff[:,:,0]*(1-2*(BASE%2))
    for j,index in enumerate(FULL):
        delta=role[j]-role[3]
        z=(first[j]-first[3]).reshape(-1,2).mean(-1)
        out['byArm'][ARMS[index]]=dict(first=ci(z),rest=ci(delta-z),total=ci(delta),
            errorRole=ci(abs(role[j]-role[0])),errorBias=ci(abs(bias[j]-bias[0])),
            closer=ci(abs(role[3]-role[0])-abs(role[j]-role[0])),
            signedBias=ci(bias[j]-bias[3]))
    gl=np.load(R/k/'gloss.npz')
    v=aggregate(gl['lp'][0].astype(float),gl['mask'])
    s0=(v[BASE]-v[BASE+N]).reshape(-1,2)
    it=v[N+E:N+E+512].reshape(-1,2,2)
    p=(s0[:,0]-s0[:,1])/2
    q=(it[:,0,0]-it[:,0,1]-it[:,1,0]+it[:,1,1])/2
    out['realVsIt']=dict(real=p.tolist(),placeholder=q.tolist(),positive=int(sum(q>0)),stronger=int(sum(p>q)),ci=ci(p-q))
    # Overlap with historical discovery names, no retraining.
    rows=read(R/'rows.json')
    oldnames=set()
    for folder in [old,prev,prior]:
        oldnames.update(r.get('name') for r in read(folder/'rows.json') if r.get('task')==4)
    idx=np.array([r['name'] not in oldnames for r in rows[:E]])
    z=np.load(R/k/'output.npz')['kl'].astype(float)
    sub=idx[BASE][::2];out['fresh']=dict(words=int(idx.sum()//16),pairs=int(sub.sum()),passed=int(good[sub].sum()),
        familyCount=len(set(np.where(idx)[0]//32)),klChange=float((z[3]-z[15])[:E][idx].mean()),slope=float((role[FULL.index(15)]-role[3])[sub].mean()))
    out['sample']={}
    for i in range(4):
        out['sample'][str(i)]={ARMS[j]:[float(u[jj,i].sum()),float(u[jj,256+i].sum()),float(s[jj,i//2,i%2]),float(z[j,i])] for jj,j in enumerate(FULL)}
    write(R/(k+'_bridge.json'),out)
    print(k,out['positive'],out['insufficient'],out['fresh'],out['byArm']['joint256'])
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:link(k)
