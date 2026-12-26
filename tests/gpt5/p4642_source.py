from p4642_score import *
def stat(tag):
    check_write(A,1<<26);r=read(A/'panel.json')
    p=valid42(tag[0]+'drift1')
    idx=read(p/'index.json');d=np.load(p/'drift.npz');take=idx['idx']
    n=len(take);f=np.array([r[i]['group']for i in take]);sci=np.arange(n)%2==0
    data=d['parts'];sl=d['slopes']
    res=dict(check=idx['checks'],keys=idx['keys'])
    def summarize(f,x,y):
        def avg(v):return cluster(f,v).mean(0)
        net=x.sum(1);ab=avg(abs(net));gross=avg(abs(x))
        score=y[:,1]-y[:,0];order=gross.sum(1).argsort()[::-1]+28
        def perc(a):return (100*a/a.sum()).tolist()
        return dict(n=len(x),families=len(set(f)),mean=avg(net).tolist(),abs=ab.tolist(),netpct=perc(ab),gross=perc(gross.sum(0)),layer=perc(gross.sum(1)),peak=order[:4].tolist(),cancellation=float(1-avg(abs(score))/gross.sum()),beforeAfter=avg(abs(y)).tolist(),drift=float(avg(abs(score))),netIntervals=[interval(cluster(f,v),cluster(f,abs(net).sum(1)))for v in abs(net).T],shareMLP=interval(cluster(f,abs(net[:,2:5].sum(1))),cluster(f,abs(net[:,:2].sum(1))+abs(net[:,2:5].sum(1))+abs(net[:,5:].sum(1)))))
    for name,m in dict(all=f==f,sci=sci,alias=~sci).items():res[name]=summarize(f[m],data[:n][m],sl[:n][m])
    if len(data)>n:
        rr=read(L/'design.json')['rows'];pairs=read(Z/'probe1/info.json')['panel']
        res['orange']=summarize(np.repeat([rr[pairs[i][0]]['group']for i in idx['edit']],4),data[n:],sl[n:])
    write(A/(tag+'_source.json'),res)
    print(res['check'],res['all']['netpct'],res['all']['peak'])
if __name__=='__main__':stat(sys.argv[1])
