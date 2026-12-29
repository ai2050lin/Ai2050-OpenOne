from p4701_gain import *
def freeze():
    store={}
    for tag in MODELS:
        arr=np.load(R/f'{tag}_old_gain.npz')
        d=arr['effects'];idx=arr['src'];x=d[:,idx];y=d[:,idx^2]
        store[tag]=dict(oldGain=float(dot(x,y).sum()/sq(x).sum()),oldSource=sha(R/f'{tag}_old_gain.npz'))
        assert not (R/tag[0]/'arms.npz').exists()
    print(store)
    write(R/'old_gain_lock.json',dict(at=time.strftime('%F %T'),values=store,protocol=sha(R/'diagnostic.md')))
def evaluate2(tag):
    v=np.load(R/f'{tag}_gain.npz')
    old=read(R/'old_gain_lock.json')['values'][tag]['oldGain']
    st={}
    w=weights(40)
    def agg(x):return w@x.reshape(40,-1).sum(1)
    src=v['src'];x=v['effects'][:,src]
    for key,m in [('focus',1),('same',3),('order',4),('relation',8)]:
        y=v['effects'][:,src^m]
        a=np.array([1,2,0]);b=np.array([2,0,1])
        # Difference of the two calibration directions cancels both recipient scores.
        dx=x[:,:,:,a,:]-x[:,:,:,b,:]
        dy=y[:,:,:,a,:]-y[:,:,:,b,:]
        g=dot(dx,dy)/np.maximum(sq(dx),1e-15)
        den=agg(sq(y))
        def R2(estimate):return ci(1-agg(sq(y-estimate))/den)
        go=dot(x,y)/np.maximum(sq(x),1e-15)
        r=sq(y-go[...,None]*x)
        scale=sq(x)*np.square(go-v[key+'_g'])
        assert np.allclose(r+scale,sq(y-v[key+'_pred']))
        st[key]=dict(cancel=R2(g[...,None]*x),directionLoss=ci(agg(r)/den),amplitudeLoss=ci(agg(scale)/den),
          increase=ci((agg(sq(y-x*v[key+'_pool'][...,None]))-agg(sq(y-g[...,None]*x)))/den))
        if key=='focus':
            st[key]['fixedOld']=R2(x*old)
        print(key, np.round([st[key]['cancel'][0],st[key]['directionLoss'][0],st[key]['amplitudeLoss'][0]],3))
    write(R/f'{tag}_diag.json',st)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        for tag in sys.argv[1:]:evaluate2(tag)
