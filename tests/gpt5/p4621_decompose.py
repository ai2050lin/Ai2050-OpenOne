from p4621_solve import *
def analyse():
    check_write(C,1<<24)
    x=np.load(ready('trace1')/'trace.npz')
    names=['flower','leafSame','leafTop','order','difference'];z={}
    for j,k in enumerate(names):
        a=x['terms'][:,:,:,j] if j<4 else x['diff']
        m=a.astype(float).mean(2)
        assert np.max(abs(m.sum((0,2))-1))<.002
        windows=np.stack([v.sum(0) for v in np.split(m,[6,12],0)],1)
        z[k]=dict(windows=np.array(ci(windows,test)).transpose(1,0,2).tolist(),total=ci(windows.sum(1),test),blocks=summary(m.transpose(1,0,2),test))
        print(k,np.round(np.array(z[k]['windows'])[...,0],3),np.round(np.array(z[k]['total'])[:,0],3))
    z['cos']={str(j):ci(x['cos'][j-20].mean(1),test)for j in (20,26,32,39)}
    write(C/'decomposition.json',z)
def causal():
    check_write(C,1<<23)
    d=ready('causal1')
    x=np.load(d/'scores.npy').astype(float).reshape(8,51,3,4,13)
    labs=np.load(B/'capture1/labels.npy')
    y=x[:,:,[0,0,0,1,2,1,1]]
    vals=np.take_along_axis(y,labs[None],axis=-1)
    gap=vals[...,0]-vals[...,1]
    gain=gap-gap[:1]
    expect=np.load(d/'expected.npy')
    res={}
    for name,raw in [('flower',gain[:,:,0]),('leafSame',gain[:,:,5]),('difference',gain[:,:,0]-gain[:,:,5]),('orderAbs',abs(gain[:,:,4]))]:
        a=raw.mean(-1).T
        loss=a[:,1,None]-a
        z=res[name]=dict(gain=ci(a,test),loss=ci(loss,test),earlyM=ci(loss[:,2]-loss[:,3],test),lateV=ci(loss[:,5]-loss[:,4],test),
            joint=ci(loss[:,7]-loss[:,5]-loss[:,2],test))
        print(name,np.round(np.array(z['gain'])[:,0],4),'contrasts',np.round(z['earlyM'],4),np.round(z['lateV'],4))
    res['zero']=np.sqrt(summary((gain[1]**2).mean(2),test)).tolist()
    res['rms']=np.sqrt(summary(((gain[1]-expect)**2).mean(2),test)).tolist()
    print('micro',np.round(res['zero'],4),np.round(res['rms'],4))
    write(C/'causal.json',res)
if __name__=='__main__':
    analyse()
    if (C/'causal1/done.json').exists():causal()
