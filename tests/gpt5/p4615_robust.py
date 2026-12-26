from p4615_score import *
def robust():
    check_write(T,1<<20)
    ok=np.array(read(T/'causal.json')['ok'])[12:]
    rr=read(E/'test1/rows.json')
    seq=[[r['ids'][r['start']:r['end']]for r in rr[j*4:j*4+4]] for j in range(12,32)]
    no=np.array([not(set(a+b)&set(c+d))for a,b,c,d in seq])
    lengths=np.array([[len(k) for k in v]for v in seq])
    align=(lengths[:,::2]==lengths[:,1::2]).all(1)
    allsame=np.ptp(lengths,axis=1)==0
    y=np.load(good(T/'rescue1')/'scores.npy').astype(float)
    err=np.var(y-y[:1],axis=-1).reshape(len(y),2,20,2,2).mean((1,4))
    x=np.load(T/'causal1/scores.npy')[:,:,12:].astype(float)
    d=np.var(x-x[0],axis=-1).mean((1,3))
    out={}
    for tag,i in [('noShared',no),('equalPair',no&align),('allEqual',no&allsame),('passEqualPair',ok&no&align),('passAllEqual',ok&no&allsame),('nonWhite',np.array([k['gold']!=9 for k in pairs[12:]]))]:
        gap=(err[9]-err[8])[i].mean(1)
        out[tag]=dict(ids=(12+np.where(i)[0]).tolist(),n=int(i.sum()),trueVsWrong=ci(gap) if i.sum()>=6 else [float(gap.mean())],wins=int((gap>0).sum()),MLPminusActive=float((d[4]-d[5])[i].mean()),headMinusActive=float((d[9]-d[10])[i].mean()))
    write(T/'robust.json',out)
    print(out)
if __name__=='__main__':robust()
