from p4622_score2 import *
def assess(y0,v,a,e):
    def center(t):return t-t.mean(-1,keepdims=True)
    obs=center(e-a)
    h=a.argmax(-1)!=e.argmax(-1)
    def err(x):return ((obs-x*center(v))**2).mean((1,2,3))
    u=err(1);c=err(.52)
    report=dict(rms=[float(np.sqrt(err(k).mean()))for k in [0,1,.52]],vsRaw=ci(u-c,test),vsZero=ci(err(0)-c,test))
    for k,b in [('q5',y0),('q12',a)]:
        for sc in (0,1,.52):
            win=b.argmax(-1)[...,None]
            v0=b+sc*v
            df=v0-np.take_along_axis(v0,win,-1)
            p=np.where(np.arange(11)==win,-np.inf,df)
            res=metric(p.max(-1),h)
            res['exact']=count((p.max(-1)>0)&h&(e.argmax(-1)==p.argmax(-1)))
            report[k+'_'+str(sc)]=res
    return report
def main():
    check_write(U,1<<23)
    d=valid('scale1');q=valid('cross1')
    assert read(q/'plan.json')['start']>(d/'progress.log').read_text().splitlines()[-1][:19]
    a=np.load(d/'scale.npz');f=np.load(q/'cross.npz')
    assert np.array_equal(a['rows']+612,f['ids'][:,12:]) and a['beta']==.52
    p=np.load(valid('predict1')/'pred.npz')
    b=f['base'][f['ids'],:11][:,None].astype(float)
    out={}
    for m,k in enumerate(['base','protected']):
        y=f['score'][m,:,:,:,:11].astype(float)
        out[k]=assess(a['y'][:,None].astype(float),a['du'][m],b[:,:,12:],y[:,:,12:])
        print(k,out[k])
        idx=np.array([[1,3],[0,2]])[None,:,:,None]
        def sel(x):return np.take_along_axis(x,idx,2)
        out[k+'Local']=assess(sel(p['y'][:,None].astype(float)),sel(p['du'][m]),sel(b),sel(y))
    write(U/'scale-test.json',out)
if __name__=='__main__':main()
