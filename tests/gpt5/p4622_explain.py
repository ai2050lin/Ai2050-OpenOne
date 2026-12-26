from p4622_base import *
def main():
    check_write(U,1<<22)
    f=np.load(valid('drift1')/'drift.npz')
    y=f['y'].astype(float);lab=f['lab'];p=f['parts'].astype(float)
    a=np.take_along_axis(y,lab[None],axis=-1)
    z=a[:,:,0]-a[:,:,1];d=p.sum(-1)
    n=(p*f['mask']).sum(-1)
    assert abs(d[0]).max()<.002
    def metrics(x):
        raw=x.reshape(51,4)
        return dict(mean=float(x.mean()),ci=ci(raw.mean(1),test),rms=float(np.sqrt((x*x).mean())))
    report={};arr=[]
    for j,alpha in enumerate([.1,.5,1.]):
        act=z[j+2]-z[1];b=alpha*d
        res=dict(q5=b[0],query=b[1]-b[0],point=b[2]-b[1],nonlinear=act-b[2])
        assert abs(sum(res.values())-act).max()<1e-7
        arr.append(np.stack([act,*res.values()]))
        u=alpha*(n[1]-n[0]);v=alpha*(n[2]-n[1])
        report[str(alpha)]={k:metrics(val)for k,val in dict(res,actual=act,nameQ=u,restQ=res['query']-u,nameP=v,restP=res['point']-v,err5=act-b[0],errT=act-b[1],errPoint=act-b[2]).items()}
        print(alpha,{k:[round(m['mean'],5),round(m['rms'],4)] for k,m in report[str(alpha)].items()})
    np.save(U/'contributions.npy',np.stack(arr))
    write(U/'decomp.json',report)
if __name__=='__main__':main()
