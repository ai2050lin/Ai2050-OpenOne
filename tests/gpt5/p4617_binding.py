"""Post-hoc test of the exact bidirectional local criterion."""
from p4617_metrics import *
def run():
    check_write(J,1<<22)
    q=np.load(J/'capture2/kernel.npy')
    a=np.load(J/'address.npz')
    rate=np.load(J/'edit1/edit.npz')['rate']
    advantage=a['advantage'];report={};rows=[]
    for j in (0,1):
        m=q[:,j*2:j*2+2,4+2*(1-j):6+2*(1-j)]
        h=(m[:,:,0]-m[:,:,1])/2
        M=h.mean(1);T=(h[:,0]-h[:,1])/2
        if not j:assert np.allclose(M,np.load(J/'gradient.npz')['observed'][:,1,2])
        e=rate[:,j*2:j*2+2]
        r=2*e*np.stack([T+M,T-M],1)
        assert np.max(abs(r-a['predAdvantage'][:,j,:,1]))<1e-7
        actual=advantage[:,j,:,1]
        center1=actual.mean(1);bias=(actual[:,0]-actual[:,1])/2
        assert np.all((center1>abs(bias))==(actual>0).all(1))
        rows.append(np.stack([M,T,r[:,0],r[:,1],*actual.T,center1,bias],-1))
        report[str(j)]={}
        for name,idx in strata17().items():
            flag=(T>abs(M))[idx];yes=(actual>0).all(1)[idx]
            pos=(T[idx]>0)
            report[str(j)][name]=dict(first=int(flag.sum()),yes=int(yes.sum()),hit=int((yes&flag).sum()),Tpositive=int(pos.sum()),
             signAgreement=int(((r[idx]>0)==(actual[idx]>0)).sum()),n=int(len(idx)),
             positives=int(np.flatnonzero(flag).size),meanAbsT=ci(abs(T[idx]),idx),meanAbsM=ci(abs(M[idx]),idx),
             actualC=ci(center1[idx],idx),actualAbsBias=ci(abs(bias[idx]),idx),
             idTerm=ci((e.sum(1)*T)[idx],idx),normTerm=ci(((e[:,0]-e[:,1])*M)[idx],idx),
             observedPairs=idx[yes].tolist(),predictedPairs=idx[flag].tolist())
        print(j,report[str(j)]['hold'])
    write(J/'binding.json',report)
    import csv
    with open(J/'binding.csv','w',newline='',encoding='utf-8-sig')as s:
        w=csv.writer(s);w.writerow(['pair','sourceForm','M','T','predA','predB','actualA','actualB','meanAdvantage','bias'])
        for j,x in enumerate(rows):
            for i,v in enumerate(x):w.writerow([i,j,*v])
if __name__=='__main__':run()
