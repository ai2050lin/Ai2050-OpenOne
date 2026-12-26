"""Supplementary uniform control and response drift across q10."""
from p4621_local import *
def main():
    check_write(C,1<<20)
    a=np.load(C/'verify1/q10.npz');idx=a['indices'];q=idx[:,12:]
    assert np.array_equal(q,np.load(C/'edits.npz')['queries'])
    g0=np.load(L/'adapter.npz')['goal']
    x=np.load(C/'edit1/scores.npz')['b']
    result={}
    for t0,base in [('q7',x[612:]),('q10',a['base'])]:
        b=base[idx].astype(float)
        y=b.copy()
        for z,i in enumerate(test):y[z,idx[z]%12<8,new[i]]+=g0[z]
        win=lambda p:np.where(idx%12<8,p[...,:11].argmax(-1),11+p[...,11:].argmax(-1))
        target=win(y)==new[test,None]
        harm=win(b)!=win(y)
        out=[]
        for r in range(2):
            h=harm.copy();h[:,[r,r+2]]=False
            learn=target[:,[r,r+2]].all(1)
            out.append([learn,learn&~h[:,:12].any(1),learn&~h.any(1)])
        z=np.array(out)
        result[t0]=dict(learn=count(z[:,0]),local=count(z[:,1]),total=count(z[:,2]),two=count(z[:,2].all(0)),external=count(harm[:,12:])*2)
    delta=a['score'][1]-a['score'][0]
    d=[]
    for z,i in enumerate(test):
        for r in range(2):
            y=delta[z,r,[r,r+2]]
            d.append(y[:,new[i]]-y[:,g[i]])
    d=np.asarray(d)
    m=np.load(C/'match.npz')['res']
    result['delta']=dict(q5Max=float(m[:,0].max()),q10RMS=float(np.sqrt((d**2).mean())),q10Mean=float(d.mean()),q10ByName=d.mean(0).tolist(),changed=count(m[:,1]>1e-5))
    print(result);write(C/'uniform.json',result)
if __name__=='__main__':main()
